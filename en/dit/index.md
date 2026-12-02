---
date: 2026-11-28 02:10:00 -0800
tags: [Diffusion, DiT, ViT, Transformer]
keywords: >-
  DiT, Diffusion Transformer, Scalable Diffusion Models with Transformers, ViT, patchify, unpatchify, 2D sin-cos position embedding, adaLN, adaLN-Zero, in-context conditioning, cross-attention, Gflops, scaling, latent diffusion, learned sigma, SiT, PixArt-alpha, MM-DiT, SD3, FLUX, Sora, PyTorch.
summary: >-
  DiT replaces the diffusion U-Net with a standard Transformer: latent patches become tokens, pass through blocks that inject time and class conditions via adaLN-Zero, and are assembled back into an image. We cover the design, a from-scratch PyTorch implementation checked against the paper's 12 configs, FashionMNIST experiments, and SiT, PixArt-alpha, SD3, FLUX and video DiTs.
layout: note
lang: en
title: "DiT: Transformers as the backbone of diffusion models"
description: "Diffusion Transformers from scratch: why replace the U-Net, patchify, adaLN-Zero conditioning, model configs and scaling, a verified PyTorch implementation, FashionMNIST experiments, and the path to SD3, FLUX and video DiTs."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;fill:#475467}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# DiT: Transformers as the backbone of diffusion models

The previous posts covered how diffusion models are trained and sampled: [DDPM](/deep-learning/en/ddpm-from-scratch/) predicts the noise, [DDIM](/deep-learning/en/ddim/) solves an ODE, and [flow matching](/deep-learning/en/flow-matching/) predicts a velocity. These methods place only one requirement on the network: **take a noisy image $$z_t$$ and a condition (time $$t$$, a class, or text), and output a tensor of the same size**. From DDPM through Stable Diffusion 1.5 (see the overall flow in [the Stable Diffusion post](/deep-learning/en/stable-diffusion/)), 2 and XL, that network has been a U-Net.

DiT (Diffusion Transformer, Peebles and Xie, 2023) [[1]](#ref-1) replaces the U-Net with an almost unmodified standard Transformer (see [the Transformer post, Section 3.1](/deep-learning/en/transformer-study/#31-the-transformer-flow-chart)). It shows that the convolutional structure of the U-Net is not essential for diffusion models, and that the generation quality of a Transformer backbone improves steadily with compute. Since then, the backbones of leading image and video generation models, such as Sora, Stable Diffusion 3, FLUX, Movie Gen and Wan, have all been variants of DiT.

The notation in this post matches the earlier posts: when diffusion runs in latent space, the input is written $$z_t$$ (as in [the Stable Diffusion post](/deep-learning/en/stable-diffusion/) and [the LDM post](/deep-learning/en/latent-diffusion/)); the DiT paper writes it as $$x_t$$. In pixel-space experiments, $$z_t$$ is just the image itself.

## References

This post mainly follows the original DiT paper [1] and the official code [2]; the ViT background comes from [3]; the follow-up work in [Section 9](#9-further-developments) draws on SiT [4], PixArt-α [5] and SD3 [6]. Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] Main paper**: Peebles, Xie. *Scalable Diffusion Models with Transformers*. ICCV 2023. [arxiv.org/abs/2212.09748](https://arxiv.org/abs/2212.09748). The model structure, the comparison of four conditioning methods, the configuration table and the scaling experiments all come from this paper.
- <a id="ref-2"></a>**[2] Official code**: [facebookresearch/DiT](https://github.com/facebookresearch/DiT). It is only a few hundred lines, and `models.py` is the whole model. The implementation in this post follows it module by module, with the same initialization.
- <a id="ref-3"></a>**[3] ViT**: Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR 2021. [arxiv.org/abs/2010.11929](https://arxiv.org/abs/2010.11929). The idea of cutting an image into patches and treating them as tokens comes from this paper.
- <a id="ref-4"></a>**[4] SiT**: Ma et al. *SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers*. ECCV 2024. [arxiv.org/abs/2401.08740](https://arxiv.org/abs/2401.08740). The network is identical to DiT; only the training objective changes, to an interpolant-based one such as flow matching, which works better with the same architecture.
- <a id="ref-5"></a>**[5] PixArt-α**: Chen et al. *PixArt-α: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis*. ICLR 2024. [arxiv.org/abs/2310.00426](https://arxiv.org/abs/2310.00426). Applies DiT to text-to-image: cross-attention reads the text, and adaLN-single reduces the parameter count.
- <a id="ref-6"></a>**[6] SD3**: Esser et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*. ICML 2024. [arxiv.org/abs/2403.03206](https://arxiv.org/abs/2403.03206). MM-DiT: text tokens and image tokens each have their own weights and interact inside one shared attention.

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background | Limits of the U-Net, what the Transformer brings, the three problems DiT must solve; comparison with ViT |
| 2 | Notation | $$D$$ and $$N$$ as in the ViT / DiT papers, and how they map to this site's notation |
| 3 | Overall structure and forward pass | Five steps: patchify, add position encoding, L blocks, final layer, unpatchify |
| 4 | Patchify and position encoding | Number of tokens $$N = (I/p)^2$$; fixed 2D sin-cos encoding |
| 5 | Conditioning, with the full code | Four methods, adaLN-Zero is the best; zero initialization makes every block an identity map at the start; code checks |
| 6 | Configurations, compute and scaling | Parameter counts and Gflops computed by code match the paper; FID follows Gflops |
| 7 | Training and sampling | The paper's DDPM setup; switching to flow matching only changes the output channels |
| 8 | FashionMNIST experiments | DiT vs. U-Net; comparison of the four conditioning methods |
| 9 | Further developments | SiT, PixArt-α, MM-DiT (SD3), FLUX, video DiT |
| 10–12 | Summary, self-check, key takeaways | |

### Prerequisites

The prerequisites for this post are listed below.

- **Transformer**: self-attention, multi-head attention, LayerNorm (see [the neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-four-kinds-of-normalization)), residual connections (see [the neural network basics post, Section 10](/deep-learning/en/nn-basics/#10-residual-connections)) and feed-forward networks. See [the Transformer post](/deep-learning/en/transformer-study/). DiT uses only the encoder part (no causal mask and no decoder).
- **U-Net backbone**: time embedding, ResBlock, downsampling/upsampling, skip connections, cross-attention. See [the Stable Diffusion post, Section 6](/deep-learning/en/stable-diffusion/#6-u-net-the-denoising-network-with-time-and-text-conditions), [Section 7](/deep-learning/en/stable-diffusion/#7-the-exact-sd-15-u-net-module-by-module) and [the DDPM post, Section 6](/deep-learning/en/ddpm-from-scratch/#6-the-noise-prediction-network).
- **Latent space**: an autoencoder (see [the neural network basics post, Section 12.1](/deep-learning/en/nn-basics/#121-autoencoder)) compresses a $$256 \times 256 \times 3$$ image into a $$32 \times 32 \times 4$$ latent, and diffusion runs in that latent. See [the LDM post](/deep-learning/en/latent-diffusion/).
- **Training objective**: the DiT paper uses DDPM (predict the noise $$\epsilon$$, plus a learned variance); the experiments in this post use [flow matching](/deep-learning/en/flow-matching/) (predict the velocity $$\epsilon - z_0$$). The backbone and the training objective are two independent choices; [Section 7](#7-training-and-sampling) shows that switching objectives only requires changing the number of output channels.

## 1. Background

DiT starts from a question: the denoising network of diffusion models has always been a U-Net, so can it be replaced by a Transformer, which has already been shown in language and vision to keep improving as it is scaled up? Below we start from how the U-Net evolved and where it falls short, explain what the Transformer brings and what has to be solved, and then compare with [ViT](/deep-learning/en/vit-clip/#3-vit) to see how the input part of DiT differs from it.


### 1.1 How diffusion backbones evolved

From 2020 to 2023 the diffusion backbone was always a U-Net, and it kept getting bigger and more complicated; after 2023, almost all leading models switched to Transformers:

| Model | Year | Backbone | Parameters | Key change |
|---|---|---|---|---|
| DDPM | 2020 | U-Net | 35.7M (CIFAR-10) | U-Net from PixelCNN++, with self-attention at 16×16 resolution |
| ADM | 2021 | U-Net | 554M (ImageNet 256) | Extensive architecture search: deeper, more attention heads, attention at three resolutions (32/16/8), BigGAN-style residual blocks, conditioning through AdaGN |
| LDM / SD 1.5 | 2022 | U-Net | 860M | Diffusion moved into a latent space; cross-attention added to read text |
| SDXL | 2023 | U-Net | 2.6B | Transformer blocks reallocated across levels (none at the highest resolution, 10 at the lowest), deepest downsampling level removed |
| **DiT-XL/2** | 2023 | **Transformer** | 675M | Removes the convolutional backbone, downsampling and skip connections of the U-Net; a standard Transformer processes latent patches (only the patchify layer is a convolution) |
| SD3 | 2024 | MM-DiT | 2B–8B | Joint attention over text and image tokens, rectified flow |
| FLUX.1 | 2024 | MM-DiT + single-stream DiT | 12B | Double-stream in the first half, shared weights for text and image in the second half; 2D RoPE |
| Sora, Movie Gen, etc. | 2024 | Video DiT | 30B for Movie Gen | Spatiotemporal patches |

The table shows a trend: every time a U-Net is scaled up, its structure has to be redesigned (ADM's architecture search, SDXL's reallocation of attention blocks), whereas a Transformer is scaled up in a fixed way: add layers, width or tokens.

### 1.2 Strengths and limitations of the U-Net

The U-Net is not a "bad" architecture, and there are clear reasons why it suits images:

- **The inductive bias of convolution.** A convolution kernel looks only at neighboring pixels (locality), and the same kernel is shared across all positions in the image (translation equivariance). Prior knowledge about images, such as "neighboring pixels are usually similar" and "the same texture looks the same wherever it appears", is built directly into the structure, so the network does not need to learn it from data.
- **Multiple scales.** After downsampling to low resolution, each position represents a large region of the original image, which suits handling the overall structure; skip connections carry high-resolution detail straight to the output. Denoising needs exactly these two kinds of information: at high noise levels it must decide the global layout, and at low noise levels it must refine details.
- **Arbitrary resolution.** Convolutions do not depend on the input size, so changing the resolution does not require changing the architecture.

But as models and datasets grow, its limitations become more and more obvious:

1. **A large design space, guided only by experience.** The number of channels at each level, the number of residual blocks per level, which levels get attention, the number of heads, and how the condition is injected are all hyperparameters to tune. Most of the ADM paper is devoted to such ablations, and SDXL tuned them all over again. When the model size changes, the old optimal configuration may no longer be optimal.
2. **No clear scaling law.** If you want to train a better model with 10 times the compute, a U-Net gives no clear answer about which direction to grow: more channels, more layers, or attention at a higher resolution all behave differently and are hard to predict.
3. **Limited global interaction.** The receptive field of convolution (see [the neural network basics post, Section 9.2](/deep-learning/en/nn-basics/#92-downsampling-and-receptive-fields)) is local, and the cost of self-attention grows quadratically with the number of positions, so a U-Net adds attention only at low-resolution levels. Pixels at high-resolution levels cannot exchange information directly, and global consistency has to be obtained indirectly through repeated downsampling.
4. **Hard to unify with other modalities.** Text, audio and video frames are all sequences. A U-Net can only "read" text in one direction through cross-attention; for video, temporal convolutions and temporal attention layers must be added on top of the spatial convolutions, and the structure gets more and more complicated.
5. **A separate engineering ecosystem.** Since 2020, the infrastructure for large-scale training (FlashAttention, tensor and sequence parallelism, mixed precision, various inference optimizations) has been developed almost entirely around Transformers. The convolutions and multi-resolution structure of a U-Net can hardly use these tools directly.

### 1.3 What the Transformer brings

Before DiT, the Transformer had already shown two important properties in other fields:

- **Predictable scaling laws.** Research on language models (Kaplan et al., 2020) found that test loss falls smoothly as a power law in the number of parameters, the amount of data and the compute, so results from small models can predict how large models will perform. This makes "spend more compute to get a better model" something that can be planned.
- **With enough data, no inductive bias is needed.** The experiments in ViT [[3]](#ref-3) are very representative: trained only on ImageNet (1.28 million images), ViT is worse than a ResNet of similar size; trained on ImageNet-21k (14 million images), the two are on par; trained on JFT-300M (300 million images), ViT beats ResNet. The paper's explanation is that the inductive bias of convolution is very useful when data is scarce, but when data is plentiful the Transformer can learn these regularities directly from data, and what it learns is more flexible than what a human builds in.

In addition, a Transformer is **the same block repeated $$L$$ times**, and every layer processes a token sequence of the same length. Scaling up the model has only three knobs: the number of layers $$L$$, the dimension $$D$$, and the number of tokens $$N$$ (determined by the patch size), which makes a systematic study of scaling laws possible.

### 1.4 The two questions DiT answers

Before DiT, some work had tried using ViT directly as the diffusion backbone (such as GenViT), but its generation quality was clearly worse than that of a U-Net, and the contemporaneous U-ViT kept U-Net-style long skip connections. DiT [[1]](#ref-1) systematically studies the design choices and scaling behavior of a Transformer backbone and answers two questions:

- **Is the convolutional inductive bias of the U-Net necessary for diffusion models?** Conclusion: no. A standard Transformer working on latents, at sufficient training scale, outperformed all U-Net diffusion models at the time.
- **Can a diffusion model keep improving steadily as the Transformer grows, as language models do?** Conclusion: yes. Generation quality measured by FID (see [the evaluation metrics post, Section 5](/deep-learning/en/metrics/#5-fid)) is strongly correlated with the compute of the network (Gflops), whether the compute comes from a deeper and wider network or from more tokens (a smaller patch).

Note the phrase "at sufficient training scale" in the first conclusion: the DiT experiments train on ImageNet for 400K to 7M steps. As with ViT, the advantage of a Transformer backbone shows up only when there is enough data and compute; with little data and short training, a U-Net that carries image priors is actually easier to train well. The small-scale experiments in [Section 8](#8-experiments-fashionmnist) let us see exactly this.

### 1.5 U-Net vs. DiT

| | U-Net | DiT |
|---|---|---|
| Image priors | Locality, translation equivariance and multiple scales are built into the structure | Almost none, only patches and position encoding |
| Small data, short training | Converges fast, works well | Converges slowly, has to learn local regularities from data |
| Large data, large compute | No clear way to scale up, gains are hard to predict | Quality improves steadily with Gflops |
| Global information | Attention only at low-resolution levels | Every token sees all other tokens in every layer |
| How to scale up | Channels and attention placement per level must be redesigned | Only adjust $$L$$, $$D$$ and the patch size |
| Unifying with text and video | Needs extra cross-attention and temporal layers | Everything is a token and can be put into one sequence |
| Engineering ecosystem | Convolution-specific optimizations | Directly reuses LLM training and inference infrastructure |
| Compute | Grows linearly with the number of pixels | Attention grows quadratically with the number of tokens, so it must work on latents together with patchify |

### 1.6 When DiT is a good fit and when it beats the U-Net

Taking the trade-offs above together, the advantages of DiT are most obvious under these conditions:

- **Large amounts of data.** One million to billions of images (ImageNet has 1.28 million; text-to-image models typically use hundreds of millions to billions of image-text pairs). The more data, the smaller the benefit of the convolutional prior and the more important the flexibility of learning from data.
- **Large training compute.** The conclusions of the DiT paper come from training runs of 400K to 7M steps; FID keeps falling with training compute without saturating, and for the same total compute a larger model does better.
- **A need to keep scaling the model.** There is a scaling law to follow: you can train small models first, estimate the performance of a large model from the trend, and decide how much compute to invest.
- **Long sequences or multimodal inputs.** In text-to-image generation, text tokens and image tokens can share one attention (SD3, FLUX); in video generation, the spatiotemporal patches of all frames form one sequence, and each token can see any position in the other frames directly, with no separate temporal layers to design.

So the typical applications of DiT are **large-scale text-to-image generation** (PixArt-α, SD3, FLUX) and **video generation** (Sora, Movie Gen, Wan, HunyuanVideo and others, see [Section 9](#9-further-developments)). Video is one of the scenarios where a Transformer backbone gains the most: the data volume is huge, the number of tokens is large, long-range dependencies in both time and space matter, and large-model engineering techniques such as sequence parallelism can be used directly to handle very long token sequences.

Conversely, with **little data, limited compute and small images** (for example tens of thousands of $$28 \times 28$$ images trained for a few thousand steps), a U-Net is usually easier to train well: the convolutional prior gives the model part of its knowledge "for free". The small experiments on FashionMNIST in [Section 8](#8-experiments-fashionmnist) are of this kind. They can be used to verify that the implementation is correct and to observe the effect of adaLN-Zero, but **they cannot be used to prove that DiT is better than a U-Net**; the advantage of DiT only shows at the scale of large data and long training.

### 1.7 Three concrete problems in using a Transformer for generation

Using a Transformer for diffusion requires solving three concrete problems, which correspond to the three design choices of DiT:


| Problem | Reason | What DiT does |
|---|---|---|
| Too many tokens | A 256×256 pixel image has 65536 pixels, and the cost of attention is proportional to the square of the number of tokens | Work on the LDM $$32\times32\times4$$ latent, and merge each $$p \times p$$ block into one token (patchify), [Section 4](#4-patchify-and-position-encoding) |
| How to inject time and class | A U-Net adds the time embedding to the features of every ResBlock; a Transformer has no such ready-made place | Compare four methods and choose adaLN-Zero: the condition produces the scale, shift and residual gate of each layer's LayerNorm, and the gate is initialized to 0, [Section 5](#5-conditioning) |
| The output must be an image | A Transformer outputs a token sequence | Map each token linearly back to predictions for $$p \times p$$ positions, then put them back by position (unpatchify), [Section 5.6](#56-final-layer-and-unpatchify) |

### 1.8 ViT: treating an image as a token sequence

The input part of DiT comes directly from ViT [[3]](#ref-3): cut the image into $$p \times p$$ patches, map each patch linearly to a token, add position encodings, and feed the tokens to a standard Transformer encoder. The structure of ViT, the [CLS] token and position encoding were covered in detail earlier in [the ViT and CLIP post, Section 3](/deep-learning/en/vit-clip/#3-vit), so here we list only how DiT differs:

| | ViT (classification) | DiT (diffusion) |
|---|---|---|
| Input | $$224 \times 224 \times 3$$ pixel image, $$p = 16$$, 196 tokens | $$32 \times 32 \times 4$$ latent, $$p = 2$$, 256 tokens |
| [CLS] token | Yes, its output is used for classification | None: diffusion needs a prediction at **every position**, so the output of every token is used |
| Position encoding | Learnable 1D encoding | Fixed 2D sin-cos encoding ([Section 4.2](#42-2d-sin-cos-position-encoding)) |
| Condition | None | Time and class enter every layer through adaLN-Zero ([Section 5](#5-conditioning)) |
| Output | [CLS] through a classification head | Each token is mapped back to $$p \times p$$ positions and assembled into an image (unpatchify) |

<figure class="ddpm-fig">
<svg viewBox="0 0 760 300" role="img" aria-label="Overall data flow of DiT">
  <defs><marker id="da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="14" y="70" width="92" height="92" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <g stroke="#2a6fdb" stroke-width="0.8" opacity="0.7">
    <line x1="37" y1="70" x2="37" y2="162"/><line x1="60" y1="70" x2="60" y2="162"/><line x1="83" y1="70" x2="83" y2="162"/>
    <line x1="14" y1="93" x2="106" y2="93"/><line x1="14" y1="116" x2="106" y2="116"/><line x1="14" y1="139" x2="106" y2="139"/></g>
  <text x="60" y="182" text-anchor="middle">Noisy latent z<tspan baseline-shift="sub" font-size="9">t</tspan></text>
  <text x="60" y="198" text-anchor="middle" class="mono">[B, C, I, I]</text>
  <line x1="108" y1="116" x2="140" y2="116" stroke="#475467" marker-end="url(#da)"/>
  <rect x="142" y="86" width="96" height="60" rx="8" fill="#fff" stroke="#475467"/>
  <text x="190" y="110" text-anchor="middle">Patchify</text><text x="190" y="128" text-anchor="middle" class="sm">+ position enc.</text>
  <line x1="240" y1="116" x2="272" y2="116" stroke="#475467" marker-end="url(#da)"/>
  <g fill="#fff4ec" stroke="#e0662b"><rect x="274" y="70" width="14" height="92" rx="3"/><rect x="291" y="70" width="14" height="92" rx="3"/><rect x="308" y="70" width="14" height="92" rx="3"/><rect x="325" y="70" width="14" height="92" rx="3"/></g>
  <text x="307" y="182" text-anchor="middle">N tokens</text><text x="307" y="198" text-anchor="middle" class="mono">[B, N, D]</text>
  <line x1="342" y1="116" x2="372" y2="116" stroke="#475467" marker-end="url(#da)"/>
  <rect x="374" y="60" width="130" height="112" rx="10" fill="#f8f9fa" stroke="#475467"/>
  <text x="439" y="96" text-anchor="middle">DiT Block × L</text>
  <text x="439" y="116" text-anchor="middle" class="sm">self-attention + MLP</text>
  <text x="439" y="134" text-anchor="middle" class="sm">condition via adaLN-Zero</text>
  <rect x="374" y="226" width="130" height="50" rx="8" fill="#ecfdf3" stroke="#12b76a"/>
  <text x="439" y="246" text-anchor="middle">Condition vector c</text><text x="439" y="264" text-anchor="middle" class="sm">time t emb. + class y emb.</text>
  <line x1="439" y1="224" x2="439" y2="174" stroke="#12b76a" marker-end="url(#da)"/>
  <line x1="506" y1="116" x2="536" y2="116" stroke="#475467" marker-end="url(#da)"/>
  <rect x="538" y="86" width="96" height="60" rx="8" fill="#fff" stroke="#475467"/>
  <text x="586" y="110" text-anchor="middle">Final Layer</text><text x="586" y="128" text-anchor="middle" class="sm">+ Unpatchify</text>
  <line x1="636" y1="116" x2="664" y2="116" stroke="#475467" marker-end="url(#da)"/>
  <rect x="666" y="70" width="80" height="92" rx="6" fill="#fff" stroke="#475467"/>
  <text x="706" y="112" text-anchor="middle">Predicted</text><text x="706" y="130" text-anchor="middle" class="sm">ε (and Σ)</text>
  <text x="706" y="182" text-anchor="middle" class="mono">[B, C_out, I, I]</text>
  <line x1="504" y1="250" x2="586" y2="250" stroke="#12b76a"/><line x1="586" y1="250" x2="586" y2="148" stroke="#12b76a" marker-end="url(#da)"/>
  <text x="380" y="30" text-anchor="middle" class="sm">Cut into patches → token sequence → standard Transformer (condition enters every layer via adaLN-Zero) → back to an image</text>
</svg>
<figcaption>Overall structure of DiT (corresponding to the left of Figure 3 in the paper). I is the side length of the latent, p is the patch side length, N = (I/p)², and D is the token dimension.</figcaption>
</figure>

After this section you should know: DiT only replaces the denoising network with a Transformer, while diffusion training and sampling stay the same; it has to solve three problems, too many tokens, how to inject the condition, and how to turn the output back into an image; and a U-Net still has the advantage on small data at small scale. The later sections unfold in this order: [Section 2](#2-notation) fixes the notation, [Section 3](#3-overall-structure-and-forward-pass) gives the overall structure, [Section 4](#4-patchify-and-position-encoding) covers patchify and position encoding, [Section 5](#5-conditioning) conditioning, [Section 6](#6-configurations-compute-and-scaling-laws) configurations and scaling laws, [Section 7](#7-training-and-sampling) training and sampling, and [Section 8](#8-experiments-fashionmnist) the FashionMNIST experiments.

## 2. Notation

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$z_t$$ | Noisy latent (the image itself in pixel-space experiments) | `z_t` | `[B, C, I, I]` |
| $$C$$ | Number of input channels (4 for an SD latent, 1 for grayscale images) | `in_channels` | |
| $$I$$ | Side length of the latent (256 image → 32) | `input_size` | |
| $$p$$ | Patch side length | `patch_size` | |
| $$N = (I/p)^2$$ | Number of tokens | `num_patches` | |
| $$D$$ | Token dimension (hidden size) | `hidden_size` | |
| $$h$$ | Number of attention heads | `num_heads` | |
| $$d_h = D/h$$ | Dimension per head | `D // self.h` | |
| $$L$$ | Number of blocks (depth) | `depth` | |
| $$t$$ | Time step (for DDPM $$0 \dots 999$$; for flow matching $$[0,1]$$, multiplied by 1000 before input) | `t` | `[B]` |
| $$K$$ | Number of classes (1000 for ImageNet) | `num_classes` | |
| $$y$$ | Class label; $$y = K$$ means the null class (used for CFG) | `y` | `[B]` |
| $$c$$ | Condition vector: time embedding + class embedding | `c` | `[B, D]` |
| $$\gamma, \beta$$ | Scale and shift of adaLN, regressed from $$c$$ | `scale`, `shift` | `[B, D]` |
| $$\alpha$$ | Residual gate of adaLN-Zero, initialized to 0 | `gate` | `[B, D]` |
| $$C_{\text{out}}$$ | Output channels: $$2C$$ when the variance is learned, otherwise $$C$$ | `out_channels` | |

How this maps to the notation used across the site: this post follows the ViT and DiT papers (the same as [the ViT and CLIP post](/deep-learning/en/vit-clip/)). $$D$$ is the site-wide Transformer width $$d$$, and $$N$$ is the sequence length (written $$T$$ elsewhere on the site; in this post $$T$$ is reserved for the total number of diffusion steps). $$h$$, $$d_h = D/h$$ and $$B$$ are the same as elsewhere, and the scaling denominator of attention is $$\sqrt{d_h}$$.

In the paper, the adaLN formula is written $$\gamma \cdot \mathrm{LN}(x) + \beta$$, while the official code writes $$\mathrm{LN}(x)\cdot(1 + \gamma) + \beta$$. The two differ only in parameterization: in the code's form, $$\gamma = \beta = 0$$ is exactly the identity transform, which works together with zero initialization. This post follows the code's form.

## 3. Overall structure and forward pass

Writing the flow chart above as formulas:

$$
\begin{aligned}
h^{(0)} &= \mathrm{Patchify}(z_t) + E_{\text{pos}} &&\in \mathbb{R}^{N \times D} \\
c &= \mathrm{Emb}_t(t) + \mathrm{Emb}_y(y) &&\in \mathbb{R}^{D} \\
h^{(\ell)} &= \mathrm{Block}_\ell\big(h^{(\ell-1)},\ c\big), \quad \ell = 1, \dots, L \\
\text{out} &= \mathrm{Unpatchify}\big(\mathrm{FinalLayer}(h^{(L)}, c)\big) &&\in \mathbb{R}^{C_{\text{out}} \times I \times I}
\end{aligned}
\tag{1}
$$

The corresponding code (the full model is in [Section 5.7](#57-the-full-model-and-initialization)):

```python
def forward(self, z_t, t, y):
    # [B, N, D], row 1 of Eq. (1)
    x = self.x_embedder(z_t).flatten(2).transpose(1, 2) + self.pos_embed
    c = self.t_embedder(t) + self.y_embedder(y, self.training)  # [B, D], row 2
    for blk in self.blocks:                                                 # row 3, L times
        x = blk(x, c)
    x = self.final_layer(x, c)  # [B, N, p*p*C_out]
    return self.unpatchify(x)   # [B, C_out, I, I], row 4
```

Compared with a U-Net, there is no downsampling, upsampling or skip connection here: all blocks work at the same resolution ($$N$$ tokens), and from the first layer on, every token can see the whole image through attention.

## 4. Patchify and position encoding

### 4.1 Patchify

Patchify cuts the latent into $$p \times p$$ blocks and turns each block into a token.

#### A minimal runnable example: patchify and unpatchify


Patchify has two equivalent forms: cut into blocks explicitly and apply a linear layer, or use a convolution whose kernel size and stride both equal $$p$$. The code below verifies that the two agree, and that unpatchify puts the tokens back into exactly the original image:

```python
import torch

B, C, I, p, D = 2, 4, 32, 2, 8
z = torch.randn(B, C, I, I)
conv = torch.nn.Conv2d(C, D, kernel_size=p, stride=p)        # the form DiT uses

# Form 1: convolution. [B, D, I/p, I/p] -> [B, N, D]
tok_conv = conv(z).flatten(2).transpose(1, 2)

# Form 2: cut into blocks and flatten, then multiply by the same weights
h = I // p
# [B, C, I, I] -> [B, N, C·p·p]
patches = z.reshape(B, C, h, p, h, p).permute(0, 2, 4, 1, 3, 5).reshape(B, h * h, C * p * p)
tok_lin = patches @ conv.weight.reshape(D, -1).T + conv.bias
# True: a convolution with stride=p is a per-block linear layer
print(torch.allclose(tok_conv, tok_lin, atol=1e-5))

# unpatchify: each token carries p·p·C numbers, put back by
# (block row, block column, row in block, column in block, channel)
# Simulate the network output
x = z.reshape(B, C, h, p, h, p).permute(0, 2, 4, 3, 5, 1).reshape(B, h * h, p * p * C)
x = x.reshape(B, h, h, p, p, C)
img = torch.einsum("nhwpqc->nchpwq", x).reshape(B, C, h * p, h * p)
print(torch.equal(img, z))                                   # True
```

Note that the numeric order inside a token differs between the two pieces of code: in patchify, the convolution weights are laid out as (channel, row in block, column in block), while in the network output the layout is (row in block, column in block, channel). It is enough for unpatchify to agree with the output convention of the final layer; the network learns this order by itself.

#### The effect of the patch size $$p$$

Patchify is a convolution whose kernel size and stride are both $$p$$. It outputs $$[B, D, I/p, I/p]$$, which is flattened into $$N$$ tokens. $$p$$ is one of the most important hyperparameters of DiT [[1]](#ref-1):

- **Halving $$p$$ quadruples the number of tokens.** The compute of attention grows about 16 times ($$N^2$$), the MLP about 4 times, and the total Gflops about 4 times;
- **The parameter count barely changes**: only the weights of patchify and the output layer are proportional to $$p^2$$;
- The paper's conclusion is that **for a fixed parameter count, a smaller patch (more compute) gives clearly better FID**. DiT-XL/2 ($$p=2$$) is the final model.

### 4.2 2D sin-cos position encoding

The attention of a Transformer is insensitive to token order, so position information must be added. DiT uses a fixed (untrained) 2D sinusoidal encoding: the first half of the $$D$$-dimensional vector encodes the column of the token and the second half encodes its row, and each half is a 1D sin-cos encoding of $$D/2$$ dimensions. Matching the code, the 1D encoding puts all the sines in the first segment and all the cosines in the second:

$$
\mathrm{PE}_{1D}(m) = \big[\sin(m\,\omega_0), \dots, \sin(m\,\omega_{D/4-1}),\ \cos(m\,\omega_0), \dots, \cos(m\,\omega_{D/4-1})\big] \in \mathbb{R}^{D/2},\qquad \omega_i = 10000^{-i/(D/4)}
$$

$$
\mathrm{PE}(r, c) = \big[\mathrm{PE}_{1D}(c),\ \mathrm{PE}_{1D}(r)\big] \in \mathbb{R}^{D}
$$

Here $$r, c$$ are the row and column index of the token. The original Transformer paper interleaves sin and cos (dimension $$2i$$ is a sine and dimension $$2i+1$$ is a cosine); this differs from the concatenation here only by a fixed permutation of dimensions, and the effect is the same.

```python
import numpy as np

def get_2d_sincos_pos_embed(D, grid_size):
    """Fixed 2D sin-cos position encoding: [grid*grid, D].
    The first D/2 dims encode the column index, the last D/2 the row index."""
    def emb_1d(d, pos):                                            # pos: [M] -> [M, d]
        # ω_i, [d/2]
        omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
        out = np.einsum("m,d->md", pos.reshape(-1), omega)         # m·ω_i, [M, d/2]
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)  # [M, d]
    ar = np.arange(grid_size, dtype=np.float64)
    g0, g1 = np.meshgrid(ar, ar, indexing="xy")             # g0 = column, g1 = row
    return np.concatenate([emb_1d(D // 2, g0), emb_1d(D // 2, g1)], axis=1)       # [N, D]
```

In the model it is stored with `register_buffer` as `[1, N, D]` and added directly to the tokens in the forward pass; it takes no part in training.

> **Pitfalls**
>
> 1. **The encoding must match the token order.** After `flatten(2)`, the convolution output lists tokens in row-major order (all columns of row 0 first), and the grid from `meshgrid(..., indexing="xy")` is also row-major, so token $$k$$ sits in row $$\lfloor k / (I/p) \rfloor$$ and column $$k \bmod (I/p)$$. Switching to `indexing="ij"` swaps rows and columns.
> 2. **A learnable position encoding cannot change resolution directly; a fixed one can simply be recomputed.** A learnable encoding is tied to the grid size used in training, so changing the resolution requires interpolation (see [the ViT and CLIP post, Section 3.4](/deep-learning/en/vit-clip/#34-position-embeddings)). One benefit of DiT's fixed encoding is that for a new resolution the table only needs to be recomputed on the new grid; later models such as SD3 and FLUX switched to RoPE (see [the Llama post, Section 5](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)) or interpolatable encodings to support multiple resolutions and aspect ratios.

## 5. Conditioning

### 5.1 Embedding time and class

The time $$t$$ is first given a 256-dimensional sinusoidal encoding (the same as in [the DDPM post, Section 6.2](/deep-learning/en/ddpm-from-scratch/#62-timestep-encoding-sinusoidal-timestep-embedding)), then mapped to $$D$$ dimensions by a two-layer MLP; the class $$y$$ looks up a $$(K + 1) \times D$$ embedding table, where the extra row is the null class. During training, the label is replaced by the null class with 10% probability, which is used for classifier-free guidance (the same as in [the DDPM post, Section 10](/deep-learning/en/ddpm-from-scratch/#10-conditional-generation-and-classifier-free-guidance)).

```python
class TimestepEmbedder(nn.Module):
    """t [B] -> sinusoidal encoding [B, 256] -> MLP -> [B, D]."""
    def __init__(self, D, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, D), nn.SiLU(), nn.Linear(D, D))

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        # [half]
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
        args = t.float()[:, None] * freqs[None]                     # [B, half]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [B, dim]

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.freq_dim))


class LabelEmbedder(nn.Module):
    """y [B] -> [B, D]. The last row (id = K) is the null class."""
    def __init__(self, num_classes, D, dropout_prob=0.1):
        super().__init__()
        self.table = nn.Embedding(num_classes + 1, D)
        self.num_classes, self.dropout_prob = num_classes, dropout_prob

    def forward(self, y, train):
        # randomly drop labels during training, for CFG
        if train and self.dropout_prob > 0:
            drop = torch.rand(y.shape[0], device=y.device) < self.dropout_prob
            y = torch.where(drop, torch.full_like(y, self.num_classes), y)
        return self.table(y)
```

Adding the two gives $$c = \mathrm{Emb}_t(t) + \mathrm{Emb}_y(y)$$. A text condition ([Section 9](#9-further-developments)) cannot be squeezed into a single vector this way and needs another approach.

### 5.2 Four ways to inject the condition

How do we feed $$c$$ into the Transformer? The paper compares four block designs [[1]](#ref-1):

| Method | What it does | Extra compute |
|---|---|---|
| **In-context** | Treat $$\mathrm{Emb}_t$$ and $$\mathrm{Emb}_y$$ as two extra tokens prepended to the sequence (like the `[CLS]` of ViT); the block itself is unchanged; the two tokens are removed before the last layer | Almost none |
| **Cross-attention** | The two embeddings form a sequence of length 2, and a cross-attention layer added after self-attention reads it (like the SD U-Net reading text) | About +15% Gflops |
| **adaLN** | Replace the scale and shift of LayerNorm with $$\gamma, \beta$$ regressed from $$c$$ | Very little |
| **adaLN-Zero** | On top of adaLN, multiply each residual branch by a gate $$\alpha$$ regressed from $$c$$, and initialize the regression layer to 0 | Very little |

In the paper's comparison on DiT-XL/2 trained for 400K steps, **adaLN-Zero has clearly the lowest FID**, in-context is the worst, and cross-attention and adaLN are in between; the compute of adaLN-Zero is also on par with the cheapest method. So the final models all use adaLN-Zero. [Section 8.2](#82-four-ways-to-inject-the-condition) repeats this comparison at small scale.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 360" role="img" aria-label="Structure of an adaLN-Zero DiT block">
  <defs><marker id="db" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
  <marker id="dg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#12b76a"/></marker></defs>
  <text x="40" y="186" text-anchor="middle">Input</text><text x="40" y="202" text-anchor="middle" class="mono">[B,N,D]</text>
  <line x1="78" y1="190" x2="98" y2="190" stroke="#475467" marker-end="url(#db)"/>
  <rect x="100" y="170" width="74" height="40" rx="6" fill="#fff" stroke="#475467"/><text x="137" y="195" text-anchor="middle">LayerNorm</text>
  <line x1="174" y1="190" x2="192" y2="190" stroke="#475467" marker-end="url(#db)"/>
  <rect x="194" y="170" width="84" height="40" rx="6" fill="#ecfdf3" stroke="#12b76a"/><text x="236" y="188" text-anchor="middle">Scale, shift</text><text x="236" y="203" text-anchor="middle" class="sm">γ₁, β₁</text>
  <line x1="278" y1="190" x2="296" y2="190" stroke="#475467" marker-end="url(#db)"/>
  <rect x="298" y="170" width="84" height="40" rx="6" fill="#fff" stroke="#475467"/><text x="340" y="188" text-anchor="middle">Multi-head</text><text x="340" y="203" text-anchor="middle" class="sm">self-attention</text>
  <line x1="382" y1="190" x2="398" y2="190" stroke="#475467" marker-end="url(#db)"/>
  <rect x="400" y="170" width="56" height="40" rx="6" fill="#ecfdf3" stroke="#12b76a"/><text x="428" y="188" text-anchor="middle">× α₁</text><text x="428" y="203" text-anchor="middle" class="sm">gate</text>
  <line x1="456" y1="190" x2="472" y2="190" stroke="#475467" marker-end="url(#db)"/>
  <circle cx="484" cy="190" r="11" fill="#fff" stroke="#475467"/><text x="484" y="195" text-anchor="middle">+</text>
  <path d="M88,190 L88,140 L484,140 L484,177" fill="none" stroke="#475467" stroke-dasharray="4 3" marker-end="url(#db)"/>
  <text x="290" y="132" text-anchor="middle" class="sm">residual</text>
  <line x1="495" y1="190" x2="520" y2="190" stroke="#475467" marker-end="url(#db)"/>
  <text x="640" y="160" text-anchor="middle">The same structure again:</text>
  <text x="640" y="182" text-anchor="middle" class="sm">LayerNorm → γ₂, β₂ → MLP</text>
  <text x="640" y="200" text-anchor="middle" class="sm">→ × α₂ → add residual</text>
  <rect x="524" y="140" width="232" height="72" rx="8" fill="none" stroke="#98a2b3" stroke-dasharray="4 3"/>
  <rect x="160" y="282" width="310" height="50" rx="8" fill="#ecfdf3" stroke="#12b76a"/>
  <text x="315" y="302" text-anchor="middle">Condition c → SiLU → Linear(D, 6D)</text>
  <text x="315" y="320" text-anchor="middle" class="sm">split into β₁, γ₁, α₁, β₂, γ₂, α₂ (weights init. to 0)</text>
  <line x1="236" y1="280" x2="236" y2="212" stroke="#12b76a" marker-end="url(#dg)"/>
  <line x1="428" y1="280" x2="428" y2="212" stroke="#12b76a" marker-end="url(#dg)"/>
  <path d="M470,307 L640,307 L640,214" fill="none" stroke="#12b76a" marker-end="url(#dg)"/>
  <text x="380" y="40" text-anchor="middle" class="sm">An adaLN-Zero DiT block (paper Fig. 3, right). Green parts are computed from c and are the same for all tokens.</text>
  <text x="380" y="62" text-anchor="middle" class="sm">At initialization α₁ = α₂ = 0, both residual branches are off, and the whole block is an identity map.</text>
</svg>
<figcaption>The adaLN-Zero block. LayerNorm itself has no learnable parameters; the scale and shift all come from the condition c.</figcaption>
</figure>

### 5.3 adaLN: letting the condition control each layer's normalization

An ordinary LayerNorm standardizes the $$D$$-dimensional vector of each token, then multiplies by a learnable scale and adds a learnable shift; these two parameters are the same for all inputs. **adaLN** (adaptive LayerNorm) replaces them with values regressed from the condition:

$$
\mathrm{adaLN}(h, c) = \mathrm{LN}(h)\odot\big(1 + \gamma(c)\big) + \beta(c),\qquad \big[\beta(c), \gamma(c)\big] = W\,\mathrm{SiLU}(c) + b
\tag{2}
$$

Here $$\mathrm{LN}$$ has no learnable parameters (`elementwise_affine=False`), and $$\gamma(c), \beta(c) \in \mathbb{R}^D$$ are the same for all tokens of one image. The idea comes from AdaIN in style transfer and StyleGAN (see [the GAN post, Section 5.5](/deep-learning/en/generative-models-2-gan/#55-stylegan)) and from FiLM, and it is the same kind of approach as the U-Net's "project the time embedding and add it to the features" ([the DDPM post, Section 6.3](/deep-learning/en/ddpm-from-scratch/#63-residual-block-conditioned-on-time-timeresblock)): **the condition changes the feature distribution of the whole layer through per-channel scaling and shifting**.

It suits $$t$$ and $$y$$ better than cross-attention: the condition is just one vector, so there is no need to "query" it token by token. It is also more direct than in-context conditioning: the condition acts on every layer, instead of being slowly read out of two extra tokens by attention.

### 5.4 adaLN-Zero: every block starts as an identity map

adaLN-Zero multiplies the output of each residual branch by one more gate $$\alpha(c)$$. The full computation of one block is:

$$
\begin{aligned}
h &\leftarrow h + \alpha_1(c) \odot \mathrm{Attn}\big(\mathrm{LN}(h)\odot(1 + \gamma_1(c)) + \beta_1(c)\big) \\
h &\leftarrow h + \alpha_2(c) \odot \mathrm{MLP}\big(\mathrm{LN}(h)\odot(1 + \gamma_2(c)) + \beta_2(c)\big)
\end{aligned}
\tag{3}
$$

The six vectors $$\beta_1, \gamma_1, \alpha_1, \beta_2, \gamma_2, \alpha_2$$ are computed at once by a single linear layer ($$D \to 6D$$), and **all the weights and biases of this linear layer are initialized to 0**. So at the start of training:

$$
\alpha_1 = \alpha_2 = 0 \ \Rightarrow\ h \leftarrow h + 0,\qquad \text{every block is an identity map}
$$

At initialization the whole network is equivalent to "patchify → final layer directly", and the output linear layer of the final layer is also initialized to 0, so **the initial output is exactly 0**.

Why is this good?

- **Deep networks are easier to train.** If every branch of a residual network outputs 0 at initialization, signals and gradients pass through all layers without loss, and early training is not destabilized by dozens of stacked random transformations. This is the same idea as initializing the scale of the last BN in each residual block to 0 (zero-γ) when training ResNets, and as the zero convolutions of [ControlNet](/deep-learning/controlnet/).
- **The gate itself is controlled by the condition.** $$\alpha(c)$$ changes with time and class, so the network can learn that "at certain time steps, the attention branch of a certain layer matters more".
- **Zero initialization does not stall training.** When the weights of the gate's linear layer are 0, its gradient with respect to its own weights is $$\partial \mathcal{L} / \partial \alpha \cdot \mathrm{SiLU}(c)^\top$$, which is nonzero as long as the gradient reaching $$\alpha$$ is nonzero. In the first step the final output layer is also 0, so no gradient reaches the blocks yet; the first step updates only the output layer, and from the second step on the gates start to leave 0 and the branches gradually take effect (item 5 of [Section 5.9](#59-code-checks) verifies this). [Section 8.3](#83-what-the-gates-learned) measures the size of the gates after training.

### 5.5 Code: the DiT block

```python
def modulate(x, shift, scale):
    """adaLN: x ⊙ (1 + scale) + shift. x: [B, N, D]; shift, scale: [B, D],
    the same for all tokens."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """adaLN-Zero block, Eq. (3). x: [B, N, D], c: [B, D]."""
    def __init__(self, D, heads, mlp_ratio=4.0):
        super().__init__()
        # no γ, β of its own; adaLN provides them
        self.norm1 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(D, heads)  # standard multi-head self-attention
        self.norm2 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(D, mlp_ratio)                                          # D -> 4D -> D
        # c -> 6 tensors of shape [B, D]
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(D, 6 * D))

    def forward(self, x, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN_modulation(c).chunk(6,
                                                                                      dim=1)
        # rows 1 and 2 of Eq. (3)
        x = x + gate1.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift1, scale1))
        x = x + gate2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift2, scale2))
        return x
```

`Attention` and `Mlp` are the standard modules from the Transformer post (here attention is implemented with `F.scaled_dot_product_attention`, and the MLP activation is the tanh approximation of GELU, as in the official code):

```python
class Attention(nn.Module):
    """Multi-head self-attention. x: [B, N, D] -> [B, N, D]."""
    def __init__(self, D, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)

    def forward(self, x):
        B, N, D = x.shape
        # each [B, h, N, D/h]
        q, k, v = self.qkv(x).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v)                  # softmax(QKᵀ/√d_h)V
        return self.proj(out.transpose(1, 2).reshape(B, N, D))


class Mlp(nn.Module):
    def __init__(self, D, ratio=4.0):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(D, int(D * ratio)), nn.Linear(int(D * ratio), D)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))
```

### 5.6 Final layer and unpatchify

The final layer also uses adaLN (only shift and scale, no gate), then a linear layer maps each token to $$p \cdot p \cdot C_{\text{out}}$$ dimensions:

```python
class FinalLayer(nn.Module):
    """[B, N, D] -> [B, N, p*p*C_out]."""
    def __init__(self, D, p, out_ch):
        super().__init__()
        self.norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(D, p * p * out_ch)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm(x), shift, scale))


def unpatchify(self, x):
    """[B, N, p*p*C_out] -> [B, C_out, I, I]."""
    B, p, c, h = x.shape[0], self.p, self.out_channels, self.grid       # h = I / p
    # the p*p*C numbers of each token are ordered (row in block, column in block, channel)
    x = x.reshape(B, h, h, p, p, c)
    x = torch.einsum("nhwpqc->nchpwq", x)  # [B, C, h, p, w, p]
    return x.reshape(B, c, h * p, h * p)
```

### 5.7 The full model and initialization

```python
class DiT(nn.Module):
    def __init__(self, input_size=32, patch_size=2, in_channels=4, hidden_size=1152,
                 depth=28,
                 num_heads=16, num_classes=1000, class_dropout_prob=0.1, learn_sigma=True):
        super().__init__()
        self.p, self.C = patch_size, in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels      # ε (and Σ)
        D = hidden_size
        # patchify: a convolution with kernel = stride = p
        self.x_embedder = nn.Conv2d(in_channels, D, kernel_size=patch_size,
                                    stride=patch_size)
        self.t_embedder = TimestepEmbedder(D)
        self.y_embedder = LabelEmbedder(num_classes, D, class_dropout_prob)
        self.grid = input_size // patch_size                                      # I / p
        self.register_buffer("pos_embed", torch.from_numpy(
            get_2d_sincos_pos_embed(D, self.grid)).float().unsqueeze(0))  # [1, N, D], fixed
        self.blocks = nn.ModuleList([DiTBlock(D, num_heads) for _ in range(depth)])
        self.final_layer = FinalLayer(D, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # all linear layers: Xavier, bias 0
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # initialize patchify as a linear layer
        w = self.x_embedder.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1)); nn.init.zeros_(self.x_embedder.bias)
        nn.init.normal_(self.y_embedder.table.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for blk in self.blocks:                                    # the "Zero" of adaLN-Zero
            nn.init.zeros_(blk.adaLN_modulation[-1].weight)
            nn.init.zeros_(blk.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)  # the initial output is 0
        nn.init.zeros_(self.final_layer.linear.bias)

    # forward: see Section 3; unpatchify: see Section 5.6
```

The version in the experiment code has one more parameter, `cond_mode`, which switches among the four block designs of [Section 5.2](#52-four-ways-to-inject-the-condition); the default `adaln_zero` is exactly the same as above.

> **Pitfalls**
>
> 1. **LayerNorm must not have learnable affine parameters.** adaLN already provides the scale and shift; with `elementwise_affine=True` there would be an extra set of condition-independent parameters, which is inconsistent with the official implementation and would also cause errors when loading the official weights.
> 2. **`1 + scale`, not `scale`.** With zero initialization `scale = 0`, so only `1 + scale` is the identity transform; writing `x * scale + shift` makes the initial output all zeros, and the network starts from a state that "multiplies all features by 0", which trains very slowly.
> 3. **All three zero initializations are needed.** The adaLN linear layer in each block, the adaLN linear layer in the final layer, and the output linear layer of the final layer. A generic initialization such as `self.apply(...)` must come first, otherwise it overwrites the zero initialization.
> 4. **The order of chunk.** The official code uses the order `shift, scale, gate` (shift first, then scale), the reverse of the order $$\gamma, \beta$$ are written in the paper's formulas. The order is arbitrary in your own implementation, but it must match when loading the official weights.
> 5. **The condition is the same for all tokens.** `shift`, `scale` and `gate` have shape `[B, D]`; before use they need `unsqueeze(1)` to become `[B, 1, D]` so they broadcast to the $$N$$ tokens.

### 5.8 The full flow of one forward pass

| Step | Computation | Shape (DiT-XL/2, 256 image) |
|---|---|---|
| 1 | Input noisy latent $$z_t$$ | `[B, 4, 32, 32]` |
| 2 | Patchify: convolution $$k = s = p$$, flatten | `[B, 256, 1152]` |
| 3 | Add the fixed 2D sin-cos position encoding | `[B, 256, 1152]` |
| 4 | $$c = \mathrm{Emb}_t(t) + \mathrm{Emb}_y(y)$$ | `[B, 1152]` |
| 5 | 28 adaLN-Zero blocks, Eq. (3) | `[B, 256, 1152]` |
| 6 | Final layer: adaLN + Linear | `[B, 256, 32]` |
| 7 | Unpatchify | `[B, 8, 32, 32]`: 4 channels each for $$\epsilon$$ and the variance |

### 5.9 Code checks

The checks below need no training; they confirm that the structure of the implementation is correct:

```python
import torch

m = DiT(input_size=28, patch_size=4, in_channels=1, hidden_size=192, depth=6, num_heads=3,
        num_classes=10, learn_sigma=False)
z, t, y = torch.randn(4, 1, 28, 28), torch.rand(4) * 1000, torch.randint(0, 10, (4,))

# 1. The output has the same shape as the input; with a learned variance the channels double
assert m(z, t, y).shape == (4, 1, 28, 28)
assert DiT(input_size=28, patch_size=4, in_channels=1, hidden_size=192, depth=2, num_heads=3,
           num_classes=10, learn_sigma=True)(z, t, y).shape == (4, 2, 28, 28)

# 2. Zero initialization: the initial output is all 0, and every block is an identity map
assert m(z, t, y).abs().max() == 0
x = torch.randn(4, 49, 192); c = torch.randn(4, 192)
assert torch.equal(m.blocks[0](x, c), x)

# 3. Position encoding: the 49 tokens are all distinct, and it takes no part in training
pe = m.pos_embed[0]
assert pe.shape == (49, 192) and torch.cdist(pe, pe).add(torch.eye(49)).min() > 0
assert "pos_embed" not in dict(m.named_parameters())

# 4. Patchify then unpatchify recovers the input (simulated with identity token contents)
h, p = 7, 4
tok = z.reshape(4, 1, h, p, h, p).permute(0, 2, 4, 3, 5, 1).reshape(4, h * h, p * p)
m.out_channels = 1
assert torch.equal(m.unpatchify(tok), z)

# 5. After one update the gates leave 0 (the gradient is nonzero)
m2 = DiT(input_size=28, patch_size=4, in_channels=1, hidden_size=64, depth=2, num_heads=2,
         num_classes=10, learn_sigma=False)
opt = torch.optim.SGD(m2.parameters(), lr=0.1)
# the first step updates only the final output layer; the gates get gradients in the second
for _ in range(2):
    loss = (m2(z, t, y) - z).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step()
assert m2.blocks[0].adaLN_modulation[-1].weight.abs().sum() > 0
print("all checks passed")
```

Item 5 deserves an explanation: at initialization the final output linear layer is 0, so in the first backward pass (see [the neural network basics post, Section 5](/deep-learning/en/nn-basics/#5-backpropagation-and-autograd)) the gradient cannot reach the earlier layers (the output layer's weights are 0, so the gradient passed back to the tokens is 0); after the first update the output layer is no longer 0, and only in the second step do the gates of the blocks receive nonzero gradients. This is normal behavior for a zero-initialized network and does not hurt training.

## 6. Configurations, compute and scaling laws

### 6.1 Four sizes

The paper follows ViT's naming and defines four sizes, each with three patch sizes (DiT-XL/2 means size XL and $$p = 2$$) [[1]](#ref-1):

| Model | Layers $$L$$ | Dimension $$D$$ | Heads | Parameters | GFLOPs ($$p$$ = 8 / 4 / 2) |
|---|---|---|---|---|---|
| DiT-S | 12 | 384 | 6 | 33M | 0.36 / 1.41 / 6.06 |
| DiT-B | 12 | 768 | 12 | 130M | 1.42 / 5.56 / 23.01 |
| DiT-L | 24 | 1024 | 16 | 458M | 5.01 / 19.70 / 80.70 |
| DiT-XL | 28 | 1152 | 16 | 675M | 7.39 / 29.04 / 118.62 |

The parameter counts and GFLOPs in the table were **actually computed** with this post's implementation: build each configuration, feed in one $$32 \times 32 \times 4$$ latent, and use PyTorch's `FlopCounterMode` to count the multiply-adds of one forward pass (the paper's "Gflops" means multiply-adds). All 12 configurations agree with the numbers given in the paper (for example DiT-XL/2: 674.8M parameters and 118.62 GFLOPs; the paper has 675M and 118.6), which shows that the structure and sizes of the implementation are correct.

```python
from torch.utils.flop_counter import FlopCounterMode

m = DiT(input_size=32, patch_size=2, in_channels=4, hidden_size=1152, depth=28,
        num_heads=16).eval()
print(sum(p.numel() for p in m.parameters()) / 1e6)              # 674.8 (M)
with FlopCounterMode(display=False) as fc, torch.no_grad():
    m(torch.randn(1, 4, 32, 32), torch.tensor([500]), torch.tensor([1]))
print(fc.get_total_flops() / 2 / 1e9)                            # 118.6 (G multiply-adds)
```

#### Working it by hand: a 256×256 image through DiT-XL/2


1. **Encode to a latent.** The SD autoencoder downsamples by a factor of 8: $$256 \times 256 \times 3 \to 32 \times 32 \times 4$$, that is, $$I = 32$$ and $$C = 4$$.
2. **Patchify.** With patch side $$p = 2$$, every $$2 \times 2 \times 4 = 16$$ numbers form one token, giving $$N = (32/2)^2 = 256$$ tokens. A linear layer maps the 16 dimensions to $$D = 1152$$ dimensions.
3. **28 DiT blocks.** Each layer applies self-attention and an MLP to the 256 tokens, and modulates them with the condition vector $$c$$. The whole network has about 675 million parameters, and one forward pass takes about 118.6 GFLOPs (the code above verified both numbers).
4. **Output.** The final layer maps each token from 1152 dimensions to $$p \times p \times 2C = 2 \times 2 \times 8 = 32$$ dimensions, which are assembled into $$32 \times 32 \times 8$$: the first 4 channels are the predicted noise $$\epsilon$$, and the last 4 channels are for the variance $$\Sigma$$.

With $$p = 4$$ instead, the number of tokens becomes 64, the compute drops to about 1/4 (29.1 GFLOPs), and the parameter count barely changes: the patch size only affects the input and output linear layers.

### 6.2 Scaling laws

The paper trained all 12 models on ImageNet 256×256 and drew three conclusions [[1]](#ref-1):

1. **Both a larger model and a smaller patch make FID fall steadily**, throughout the whole training run, with no saturation.
2. **What determines quality is compute, not the parameter count.** FID is strongly correlated with Gflops across the 12 models; DiT-XL/8 has the most parameters but only 7.4 Gflops, and does worse than DiT-B/2, which has far fewer parameters.
3. **A small model trained longer cannot catch up with a large one.** Plotted against total training compute (Gflops × steps × batch), larger models do better for the same total compute.

The final DiT-XL/2, trained for 7 million steps, reaches an FID of 2.27 on ImageNet 256×256 class-conditional generation (CFG scale 1.5), beating all U-Net-based diffusion models at the time. Each forward pass takes only 118.6 GFLOPs, an order of magnitude less than pixel-space ADM (about 1120 GFLOPs) and on par with LDM-4 (103.6 GFLOPs).

## 7. Training and sampling

### 7.1 The paper's setup

DiT itself is only a network architecture; the training recipe follows existing practice entirely [[1]](#ref-1):

- **Latent**: use the Stable Diffusion autoencoder, which encodes a 256 image into $$32 \times 32 \times 4$$, multiplied by the scaling factor 0.18215 (see [the Stable Diffusion post, Section 4.2](/deep-learning/en/stable-diffusion/#42-scaling-factor)).
- **Diffusion process**: DDPM, $$T = 1000$$, linear $$\beta$$ schedule ($$10^{-4}$$ to $$0.02$$); the network predicts the noise $$\epsilon$$ and also **learns the variance** following Improved DDPM: the last $$C$$ output channels $$v$$ interpolate between two candidate variances, $$\Sigma_\theta = \exp\big(v \log\beta_t + (1-v)\log\tilde\beta_t\big)$$, trained with the variational lower bound term. So the number of output channels is $$2C = 8$$.
- **Optimization**: AdamW (see [the neural network basics post, Section 7.1](/deep-learning/en/nn-basics/#71-from-sgd-to-adamw)), a constant learning rate of $$10^{-4}$$, no weight decay, no warmup (see [the neural network basics post, Section 7.2](/deep-learning/en/nn-basics/#72-learning-rate-schedules)), batch size 256, EMA (see [the neural network basics post, Section 7.3](/deep-learning/en/nn-basics/#73-ema-a-moving-average-of-the-parameters)) with decay 0.9999; the only data augmentation is horizontal flipping. The paper points out that training is stable without learning-rate warmup or extra regularization, which it credits largely to the adaLN-Zero initialization.
- **Sampling**: 250-step DDPM, with CFG.

### 7.2 Switching to flow matching

The training objective is decoupled from the network: the training and sampling code in [the flow matching post, Section 7](/deep-learning/en/flow-matching/#7-implementation) can be used directly once the Tiny U-Net is replaced by a DiT. Only two things need to change:

1. **Output channels**: predict only the velocity and do not learn the variance, `learn_sigma=False`, $$C_{\text{out}} = C$$;
2. **Time input**: $$t \in [0, 1]$$ is multiplied by 1000 before the sinusoidal encoding (the same as how the flow matching post handles the U-Net).

```python
def fm_loss(model, z0, y):
    """Flow matching loss, network is a DiT. z0: [B,C,I,I], y: [B]
    (label dropout is done in LabelEmbedder)."""
    B = z0.shape[0]
    eps = torch.randn_like(z0)                                     # ε ~ N(0, I)
    t = torch.rand(B)                                               # t ~ U(0, 1)
    z_t = (1 - t.view(B, 1, 1, 1)) * z0 + t.view(B, 1, 1, 1) * eps  # z_t = (1−t) z0 + t ε
    return F.mse_loss(model(z_t, t * 1000.0, y), eps - z0)         # target velocity ε − z0
```

This is exactly what SiT [[4]](#ref-4) does: the network is identical to DiT, and only the training objective changes, to interpolant/velocity prediction, which lowers FID on ImageNet 256 from 2.27 to 2.06.

### 7.3 An implementation detail of CFG

The official code's `forward_with_cfg` applies guidance only to the **first 3 channels** of the output. A code comment says this is to reproduce the numbers in the paper; the standard practice is to apply guidance to all $$C$$ noise channels (not to the variance channels). When implementing it yourself, or when using a different number of channels, apply guidance to all noise channels.

> **Pitfalls**
>
> 1. **When the variance is learned, only the first $$C$$ channels are $$\epsilon$$.** When training with MSE, compute the loss only on the first $$C$$ channels; the last $$C$$ channels are trained with the variational lower bound. At sampling time, also treat only the first $$C$$ channels as the noise prediction.
> 2. **The latent scaling factor.** Multiply by 0.18215 before feeding the DiT and divide it back before decoding, otherwise the variance of the latent does not match a standard Gaussian (discussed in detail in the LDM post).
> 3. **The train/inference switch for label dropout.** Label dropout takes effect only under `model.train()`; before sampling, call `model.eval()` and pass the null class id explicitly to get the unconditional branch, rather than relying on random dropout.

## 8. Experiments: FashionMNIST

Using the flow matching loss of [Section 7.2](#72-switching-to-flow-matching), we train a small class-conditional DiT on FashionMNIST ($$28 \times 28 \times 1$$, in pixel space): $$p = 4$$ (49 tokens), $$D = 192$$, $$L = 6$$, 3 heads, about 4.2M parameters. The optimizer is AdamW with learning rate $$3 \times 10^{-4}$$ (constant after 100 warmup steps), batch size 128, EMA 0.999, and 2500 training steps, which take about 23 minutes on a 4-core CPU. We also trained a $$p = 2$$ version (196 tokens, $$D = 128$$, $$L = 6$$, 4 heads, about 1.9M parameters, 2500 steps in about 60 minutes), and continued training the $$p = 4$$ model from 2500 to 7500 steps (another 41 minutes or so, with the optimizer state re-initialized). To compare at the same number of steps, the U-Net was continued from 2500 to 7500 steps in exactly the same way (about 39 minutes).

The baseline is the Tiny U-Net trained in [the flow matching post, Section 8](/deep-learning/en/flow-matching/#8-experiments-fashionmnist): the same loss, batch size, number of steps and sampler. The U-Net and the $$p = 4$$ DiT have almost the same compute per image for one forward pass (0.131 and 0.137 G multiply-adds) and similar time per training step (about 0.5 seconds), so at 2500 steps this is a comparison at **equal compute**; the $$p = 2$$ DiT has fewer parameters but 4 times as many tokens, and its compute is about 0.29 G multiply-adds.

For a quantitative comparison, we also trained a small FashionMNIST classifier (test accuracy 89.3%), generated 1000 images for each model (100 per class, 50 Euler steps), and computed:

- **Class accuracy**: the fraction of generated images that the classifier assigns to the specified class;
- **Feature Fréchet distance (FD)**: the distance between the Gaussian distributions of the generated images and 10,000 test images, on the 128-dimensional features from the classifier's penultimate layer (computed the same way as FID, with this small classifier as the feature extractor). Lower is better.

### 8.1 DiT vs. U-Net

![Generation results of DiT and U-Net](/deep-learning/assets/dit/dit_vs_unet.png)

Each row is one class, the three models use the same initial noise, CFG $$w = 3$$, 50 Euler steps. Quantitative results (1000 images):

| Model | Parameters | Forward per image (G multiply-adds) | Training steps | Class accuracy $$w=1$$ / $$w=3$$ | Feature FD $$w=1$$ / $$w=3$$ |
|---|---|---|---|---|---|
| U-Net | 0.46M | 0.131 | 2500 | 48.7% / 87.8% | 107.5 / 33.5 |
| DiT $$p=4$$ | 4.17M | 0.137 | 2500 | 23.0% / 52.0% | 231.8 / 116.5 |
| DiT $$p=2$$ | 1.87M | 0.291 | 2500 | 21.6% / 45.9% | 268.4 / 147.1 |
| U-Net | 0.46M | 0.131 | 7500 | 78.4% / 97.4% | 26.1 / 26.9 |
| DiT $$p=4$$ | 4.17M | 0.137 | 7500 | 83.9% / 99.3% | 9.7 / 25.3 |

**At 2500 training steps, DiT is clearly worse than the U-Net.** The outlines and classes of the images are roughly right, but the surfaces are covered with speckle-like noise, and with $$p=4$$ you can also see $$4 \times 4$$ block boundaries. This is not an implementation error: the parameter counts and compute in [Section 6](#6-configurations-compute-and-scaling-laws) match the paper exactly, and the training loss falls normally. Measuring the velocity error on the test set separately for each time step shows where DiT falls behind:

| $$t$$ | 0.02 | 0.05 | 0.1 | 0.3 | 0.5 | 0.8 | 0.95 |
|---|---|---|---|---|---|---|---|
| U-Net | 0.840 | 0.570 | 0.401 | 0.238 | 0.217 | 0.252 | 0.256 |
| DiT $$p=4$$, 2500 steps | 0.810 | 0.656 | 0.517 | 0.317 | 0.275 | 0.278 | 0.291 |
| DiT $$p=2$$, 2500 steps | 0.657 | 0.548 | 0.451 | 0.319 | 0.286 | 0.270 | 0.277 |
| U-Net, 7500 steps | **0.469** | **0.363** | **0.285** | **0.190** | 0.178 | 0.217 | 0.234 |
| DiT $$p=4$$, 7500 steps | 0.515 | 0.399 | 0.311 | 0.198 | **0.170** | **0.185** | **0.217** |

At 2500 steps, DiT's error is mainly larger in the range $$t = 0.05 \sim 0.5$$, the stage where the local structure and texture of the image take shape. A U-Net's convolutions by nature look only at neighboring pixels and share weights across all positions, so local regularities such as "neighboring pixels should be similar" do not need to be learned; every DiT token can see the whole image from the start, but these local regularities have to be learned from data, which hurts when both the data and the amount of training are small. This is the so-called **inductive bias**: convolution builds prior knowledge about images into the structure, a Transformer does not, and it has to make up for it with more data and compute.

**With more training, DiT can also generate clean images.** After the same $$p = 4$$ DiT is trained to 7500 steps, the error drops clearly at all time steps, the generated images are sharp and clean, the feature FD at $$w = 3$$ falls from 116.5 to 25.3, and the class accuracy is 99.3%:

![DiT after 2500 and 7500 training steps](/deep-learning/assets/dit/dit_longer.png)

**Comparison at the same number of steps: both trained to 7500 steps.** We continued the U-Net from 2500 to 7500 steps in the same way (same optimizer, learning rate, batch size and EMA, with the optimizer state likewise re-initialized). The two models have almost the same compute per image (0.131 and 0.137 G multiply-adds), so the total training compute is the same. The results:

![U-Net and DiT both trained for 7500 steps](/deep-learning/assets/dit/dit_vs_unet_7500.png)

![Training loss from step 2500 to 7500](/deep-learning/assets/dit/dit_curves_7500.png)

- **Generation metrics: DiT is slightly better.** At $$w = 3$$, DiT has a class accuracy of 99.3% and an FD of 25.3, versus 97.4% and 26.9 for the U-Net; at $$w = 1$$ (no CFG) the gap is larger, with an FD of 9.7 for DiT and 26.1 for the U-Net, and an accuracy of 83.9% versus 78.4%.
- **Training loss: almost identical.** The average loss over the last 500 steps is 0.234 for DiT and 0.237 for the U-Net. In the loss curves the U-Net is still ahead during steps 2500–4000, after which the two curves basically coincide.
- **By time step: each has its strengths.** The U-Net still has smaller errors at the low-noise end ($$t \le 0.3$$, local details), while DiT has smaller errors at the high-noise end ($$t \ge 0.5$$, global structure). This agrees with the inductive-bias explanation: convolution is good at local regularities, while attention lets every token see the whole image directly, which helps decide the global layout.
- **From the samples**, the quality of the two is close and it is hard to tell them apart by eye; DiT produces more varied patterns on dresses and shirts, and both do poorly on sandals (row 6).

**This comparison has to be taken with a grain of salt.** It is a comparison at "the same number of training steps and the same compute per step", much fairer than the one at 2500 steps, but it still has several limitations:

1. **The parameter counts differ.** DiT has 4.17M parameters, 9 times as many as the U-Net (0.46M). The two are aligned by compute per image (the comparison method of the DiT paper), not by parameter count.
2. **The first 2500 steps of the U-Net used the learning-rate schedule of the flow matching post** (OneCycle), and only the last 5000 steps match DiT's; DiT used a constant learning rate throughout.
3. **There is only one random seed**, and the generation metrics are computed from 1000 images and the features of a small classifier. A 2-point difference in accuracy and a 1.6 difference in FD at $$w = 3$$ are both within the range of possible random fluctuation; the FD gap at $$w = 1$$ (9.7 vs. 26.1) is larger and somewhat more trustworthy.
4. **Neither model has been trained to convergence**, so the results might still change with more training.

So the conclusion we can draw is: **on this small dataset, once the amount of training is sufficient, DiT can at least catch up with a U-Net of the same compute, and is slightly better on the generation metrics without CFG and on the error at the high-noise end; early in training the U-Net is clearly better.** This agrees with [Section 1](#1-background): the convolutional prior gives the U-Net a faster start, and this advantage gradually disappears as training grows. But the result does not show that DiT is better at large scale, nor that it is necessarily better on this dataset.

**What this experiment can and cannot show.** FashionMNIST has only 60,000 grayscale images of $$28 \times 28$$, trained for a few thousand steps, which is exactly the "little data, short training" case from [Section 1](#1-background): the U-Net's convolutional prior gives it a clear lead early in training, and DiT catches up as training grows, consistent with the analysis in [Section 1](#1-background). The advantage of DiT over the U-Net (quality improving steadily with compute, and surpassing the U-Net at large scale) was established on ImageNet at the scale of hundreds of thousands to millions of steps; this small experiment cannot reproduce it and should not be used to judge which architecture is better. What it can verify is that the implementation is correct, that adaLN-Zero converges faster ([Section 8.2](#82-four-ways-to-inject-the-condition)), and that the gates change with the time step ([Section 8.3](#83-what-the-gates-learned)).

**$$p = 2$$ vs. $$p = 4$$.** The $$p = 2$$ model has less than half the parameters but 4 times the tokens and about twice the compute; it has a lower training loss (the figure in [Section 8.2](#82-four-ways-to-inject-the-condition)), a clearly smaller error at the lowest noise end ($$t \le 0.05$$), and the block boundaries are gone; but at 2500 steps its error in the middle time range is on par with $$p = 4$$, and its generation metrics are slightly worse. At this scale, "a smaller patch is better" shows up only in the training loss and the details; seeing a conclusion as clear as the paper's would require longer training.

### 8.2 Four ways to inject the condition

We replace the block with the other three designs from [Section 5.2](#52-four-ways-to-inject-the-condition), keep everything else identical, and train each for 400 steps (adaLN-Zero uses the first 400 steps of the main experiment), then compare the training losses (right panel; the left panel is the 2500-step training loss of the three models in [Section 8.1](#81-dit-vs-u-net)):

![Training loss curves](/deep-learning/assets/dit/dit_curves.png)

Average training loss over steps 300–400:

| adaLN-Zero | adaLN | In-context | Cross-attention |
|---|---|---|---|
| 0.394 | 0.407 | 0.417 | 0.434 |

- **adaLN-Zero converges fastest**, leading by the largest margin in the first 200 steps (the smoothed curve in the figure is about 0.51 at step 200, versus 0.60–0.71 for the other three); it is still the lowest at 400 steps. This agrees with the conclusion of Figure 5 in the paper.
- **The only difference between adaLN and adaLN-Zero is the gate and zero initialization**; the early gap is clear, showing that "every block starting as an identity map" does make training smoother.
- At this scale the final gaps among the four methods are small; the gaps in the paper were measured on DiT-XL/2 at 400K steps. Treat this only as a trend.

### 8.3 What the gates learned

For the $$p = 4$$ model trained for 7500 steps, at three time steps we compute the average of the gates $$\lvert\alpha_1\rvert$$ (attention branch) and $$\lvert\alpha_2\rvert$$ (MLP branch) of every block (averaged over the 10 classes and the 192 dimensions). At initialization they are all 0:

| block | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| $$t = 0.05$$: attention / MLP | 0.08 / 0.24 | 0.08 / 0.26 | 0.11 / 0.31 | 0.10 / 0.34 | 0.14 / 0.46 | 0.22 / 0.55 |
| $$t = 0.5$$: attention / MLP | 0.10 / 0.23 | 0.14 / 0.23 | 0.19 / 0.27 | 0.17 / 0.31 | 0.24 / 0.40 | 0.30 / 0.42 |
| $$t = 0.95$$: attention / MLP | 0.12 / 0.26 | 0.18 / 0.23 | 0.22 / 0.26 | 0.20 / 0.30 | 0.26 / 0.32 | 0.30 / 0.31 |

- All the gates have left 0, and overall the deeper the block, the larger the gate.
- **The gates change with the time step.** The gates of the attention branch are larger at the high-noise end ($$t = 0.95$$), and the gates of the MLP branch are largest in the deep layers at the low-noise end (0.55). One possible explanation: when the input is almost pure noise, the global structure has to be decided by information exchanged between tokens; when the last bit of noise is removed, the work is mostly local per-token correction. This is exactly what "the gates are regressed from the condition $$c$$" is for: the same network automatically adjusts the weight of each branch at different time steps.

## 9. Further developments

After DiT, almost all large-scale image and video generation models switched to a Transformer backbone, and the main changes concentrate in two places: the **training objective** (from DDPM to flow matching) and **how text conditions are injected** (a class is one vector, text is a sequence of tokens).

| Model | Year | Main changes relative to DiT |
|---|---|---|
| U-ViT | 2023 | Contemporaneous with DiT. Time, condition and image are all tokens (in-context), with U-Net-style long skip connections between shallow and deep layers |
| SiT [[4]](#ref-4) | 2024 | The network is unchanged; the training objective becomes an interpolant such as flow matching, and FID goes from 2.27 to 2.06 with the same architecture |
| PixArt-α [[5]](#ref-5) | 2023 | Text-to-image: every block gets a cross-attention that reads T5 text tokens; adaLN-single lets all blocks share one MLP that computes the modulation parameters from $$t$$, with only a learnable offset per layer, cutting the parameter count by about 27% |
| SD3 (MM-DiT) [[6]](#ref-6) | 2024 | Text tokens and image tokens each have their own weights (two streams) and are concatenated inside attention for joint attention; $$t$$ and the pooled text vector are injected through adaLN; trained with rectified flow |
| FLUX.1 | 2024 | The first several layers are MM-DiT-style double-stream blocks, followed by single-stream blocks with shared weights for text and image; position encoding switches to 2D RoPE; about 12B parameters |
| Video DiT | 2024– | The video latent is cut into blocks over time and space together (spacetime patches), and the number of tokens grows a lot; Sora, Movie Gen, Wan, HunyuanVideo and others all follow a "spatiotemporal VAE + DiT + flow matching" design, see [the real-time video diffusion post](/deep-learning/fast-video-diffusion/) |

**Why text conditions no longer use adaLN.** A class is just one vector, and adaLN compresses it into per-layer scale and shift quite well; text is a sequence of (tens to hundreds of) tokens, and compressing it into one vector would lose most of the information. So text-to-image DiTs usually keep adaLN only for injecting the time (and a pooled global text vector), and use cross-attention (PixArt-α) or joint attention (MM-DiT) to read the full sequence of text tokens.

**The joint attention of MM-DiT** (SD3) can be written as follows: the text tokens $$h_{\text{txt}}$$ and the image tokens $$h_{\text{img}}$$ each compute $$Q, K, V$$ with their own weights, the results are concatenated along the sequence dimension for a single attention, and after the output is split, each part goes through its own MLP:

$$
[Q; K; V] = \big[\,W^{\text{txt}}_{qkv} h_{\text{txt}}\ \big\|\ W^{\text{img}}_{qkv} h_{\text{img}}\,\big],\qquad
\mathrm{Attn} = \mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_h}}\Big)V
$$

In this way text and image can communicate in both directions (cross-attention only lets the image read the text), while the representations of the two modalities do not have to share one set of weights.

## 10. Summary

DiT changes only the backbone of the diffusion model; the training objective and the sampler follow existing practice. Putting the conclusions of the whole post together:

| | U-Net (SD 1.5, ADM) | DiT |
|---|---|---|
| Input handling | Convolutions act directly on the latent | Patchify: $$p \times p$$ blocks become $$N = (I/p)^2$$ tokens |
| Position information | Convolution carries position itself | Fixed 2D sin-cos encoding |
| Backbone | Multi-resolution, downsampling, upsampling, skips | $$L$$ Transformer blocks at one resolution, no skips |
| Time and class conditions | Projected and added to every ResBlock | adaLN-Zero: regress the scale, shift and residual gate of each layer, with gates initialized to 0 |
| Text condition | Cross-attention | PixArt-α uses cross-attention; SD3 / FLUX use joint attention |
| How to scale up | Redesign channels and attention placement per level | Only adjust $$L$$, $$D$$, $$p$$; FID falls steadily with Gflops |
| Small data, short training | Converges fast | Converges slowly (clearly behind at 2500 steps on FashionMNIST) |
| After sufficient training | — | Catches up with a U-Net of the same compute (7500 steps on FashionMNIST); FID 2.27 on ImageNet 256, beating all U-Net diffusion models |

Among the four conditioning methods, adaLN-Zero works best, and its compute is on par with the cheapest method. The comparison of DiT-XL/8 and DiT-B/2 shows that what determines quality is compute, not the parameter count. Switching to flow matching only requires changing the output channels and the time input, and this line of work later grew into SiT, SD3 and FLUX.

## 11. Self-check

1. What does DiT remove from the U-Net, and what does it keep? What two questions does it answer?
2. How does the input part of DiT differ from that of ViT? Why does DiT not need a [CLS] token?
3. When the patch side $$p$$ is reduced from 4 to 2, how do the number of tokens, the Gflops and the parameter count change?
4. How is DiT's 2D sin-cos position encoding constructed? The code concatenates the two parts while the original paper interleaves them; does it make a difference?
5. What are the four conditioning methods compared in the paper? Which is the best?
6. Why is the adaLN formula written as $$\mathrm{LN}(x) \odot (1 + \gamma) + \beta$$ rather than $$\gamma \odot \mathrm{LN}(x) + \beta$$?
7. What does the "Zero" in adaLN-Zero refer to? What is the output of the whole network at initialization? Why can the gates still leave 0?
8. Why must the LayerNorm in DiT be set to `elementwise_affine=False`?
9. DiT-XL/8 has the most parameters; why does it do worse than DiT-B/2?
10. The paper's DiT outputs $$2C$$ channels; what are they? What has to change when switching to flow matching?
11. In the FashionMNIST experiment, why is DiT clearly worse than the U-Net at 2500 steps? Does this experiment show that DiT is better than the U-Net?
12. Why do text-to-image DiTs no longer use adaLN to inject text?

<details markdown="1">
<summary>Answers</summary>

1. It removes the convolutional backbone, downsampling, upsampling and skip connections of the U-Net, keeping only the single convolution of patchify and standard Transformer blocks. It answers that the convolutional inductive bias of the U-Net is not essential for diffusion models, and that the generation quality of a Transformer backbone improves steadily with compute.
2. DiT cuts the $$32 \times 32 \times 4$$ latent into blocks with $$p = 2$$, uses a fixed 2D sin-cos position encoding, has no [CLS], and unpatchifies the output back into an image. Diffusion needs a prediction at every position, so the outputs of all tokens are used, and no token that summarizes the whole image is needed.
3. The number of tokens becomes 4 times as large; attention grows about 16 times and the MLP about 4 times, so total Gflops grow about 4 times (DiT-XL/4 is 29.1, DiT-XL/2 is 118.6); the parameter count barely changes, since only the weights of patchify and the output layer are proportional to $$p^2$$.
4. The first $$D/2$$ dimensions are the 1D sin-cos encoding of the column and the last $$D/2$$ dimensions are that of the row; each 1D encoding puts $$D/4$$ sines first, then $$D/4$$ cosines, with frequencies $$\omega_i = 10000^{-i/(D/4)}$$. Concatenating versus interleaving differs only by a fixed permutation of dimensions and the effect is the same, but when loading someone else's weights it has to match the original implementation.
5. In-context (the condition as extra tokens), cross-attention, adaLN and adaLN-Zero. adaLN-Zero has the lowest FID and in-context is the worst.
6. The code's form is exactly the identity transform at $$\gamma = \beta = 0$$, which works together with zero initialization; with $$\gamma \odot \mathrm{LN}(x)$$, zero initialization would multiply all features by 0.
7. The weights and biases of the linear layer that regresses $$\beta, \gamma, \alpha$$ are initialized to 0, so $$\alpha = 0$$ and every block is an identity map; the output linear layer of the final layer is also 0, so the initial output is exactly 0. The gradient of the gate's linear layer with respect to its own weights is $$\partial \mathcal{L} / \partial \alpha \cdot \mathrm{SiLU}(c)^\top$$; after the first step updates the output layer, the gradient reaching $$\alpha$$ is no longer 0, and from the second step on the gates leave 0.
8. The scale and shift are all provided by adaLN from the condition; an extra set of condition-independent affine parameters is both redundant and inconsistent with the official implementation, and loading the official weights would fail.
9. What determines quality is compute, not the parameter count. DiT-XL/8 has only 16 tokens and 7.4 Gflops per forward pass; DiT-B/2 has 256 tokens and 23 Gflops.
10. The first $$C$$ channels are the predicted noise $$\epsilon$$, and the last $$C$$ channels interpolate between $$\beta_t$$ and $$\tilde\beta_t$$ to give the variance $$\Sigma$$. When switching to flow matching, the variance is not learned and the output channels become $$C$$; the time $$t \in [0, 1]$$ is multiplied by 1000 before the sinusoidal encoding.
11. The U-Net's convolutions build locality and translation equivariance into the structure, while DiT has to learn these local regularities from data, which hurts when both the data and the amount of training are small (the error is mainly larger in $$t = 0.05 \sim 0.5$$). No: after 7500 steps DiT only catches up with the U-Net, the parameter counts differ, and there is only one seed; the advantage of DiT shows only at the scale of large data and long training.
12. A class is one vector, which can be compressed into per-layer scale and shift; text is tens to hundreds of tokens, and compressing it into one vector would lose most of the information. So text-to-image DiTs use adaLN only to inject the time (and a pooled global text vector), and use cross-attention or joint attention to read the full text sequence.

</details>

## 12. Key takeaways

- **The problem DiT solves.** It shows that diffusion models do not need a U-Net: a standard Transformer is enough, and the generation quality of a Transformer backbone improves steadily with compute, so scaling experience from other fields carries over.
- **The structure has only five steps.** Patchify ($$p \times p$$ blocks become tokens) → add a fixed 2D sin-cos position encoding → $$L$$ Transformer blocks → final layer → unpatchify. Working on the LDM latent keeps the number of tokens manageable.
- **The condition is injected with adaLN-Zero.** The time and class embeddings are added into $$c$$, which regresses the LayerNorm scale, shift and residual gate of each block; the gates are initialized to 0, so every block starts as an identity map and the initial output is 0, which makes training stable without warmup.
- **Quality follows compute.** The smaller the patch and the larger the model, the higher the Gflops and the lower the FID; for the same parameter count, a smaller patch is better.
- **The network and the training objective are decoupled.** The paper uses DDPM (predict $$\epsilon$$ + learned variance); switching to flow matching only requires changing the output channels and the time input, which is what SiT and SD3 do.
- **When to use it.** The advantage of DiT lies in settings with large data, large compute and a need to keep scaling up; the typical applications are large-scale text-to-image and video generation; with little data and short training, a U-Net with its convolutional prior is easier to train well. In the small FashionMNIST experiment, at equal compute and 2500 steps DiT is clearly worse than the U-Net; after both are trained to 7500 steps, the training losses are almost identical, DiT's generation metrics are slightly better (more clearly without CFG), and the U-Net still has smaller errors at the low-noise end. At this scale, it only shows that DiT can catch up with a U-Net after enough training, and cannot be used to judge which architecture is better. Among the four conditioning methods, adaLN-Zero converges fastest.
- **The main line afterwards.** Text conditions switch to cross-attention or the joint attention of MM-DiT, the training objective switches to rectified flow (see [the flow matching post, Section 5](/deep-learning/en/flow-matching/#5-rectified-flow-straight-paths-and-reflow)), position encoding switches to RoPE, and the design extends to the spatiotemporal patches of video.
- **Pitfalls**: LayerNorm has no affine parameters, and adaLN is written as `1 + scale`; all three zero initializations are needed, and a generic initialization must come before them; the position encoding and the tokens are both laid out in row-major order; when the variance is learned, only the first $$C$$ channels are the noise prediction; call `model.eval()` before sampling and pass the null class explicitly for the unconditional branch.
