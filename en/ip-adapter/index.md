---
date: 2026-11-27 03:55:00 -0800
tags: [Diffusion, IP-Adapter, CLIP, Transformer, Control, Stable Diffusion]
keywords: >-
  IP-Adapter, image prompt, decoupled cross-attention, CLIP image embedding, OpenCLIP ViT-H/14, image projection, IP-Adapter Plus, IP-Adapter FaceID, Stable Diffusion 1.5, SDXL, ControlNet, T2I-Adapter, diffusers, PyTorch.
summary: >-
  How IP-Adapter lets Stable Diffusion take an image as a prompt: a frozen CLIP image encoder turns the reference into 4 image tokens, and every cross-attention gets a new pair of K, V projections whose attention is computed separately from the text branch and then added. Covers why decoupling matters, training dropout, and λ and CFG at inference, with an exact verified SD 1.5 implementation, diffusers usage, and the Plus / Face / FaceID variants.
layout: note
lang: en
title: "IP-Adapter: images as prompts for diffusion models"
description: "How IP-Adapter lets Stable Diffusion take an image as a prompt: CLIP image features projected to tokens, decoupled cross-attention with new key/value projections, why decoupling matters, training data and dropout, inference scale and CFG, an exact verified SD 1.5 implementation, diffusers usage, combining with ControlNet / T2I-Adapter, and the Plus / Face / FaceID variants."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .lane{font-size:14px;font-weight:600}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# IP-Adapter: images as prompts for diffusion models

Many things are hard to say in words: a specific art style, a person's face, the pattern on a piece of clothing. The most direct way to say "draw something that feels like this picture" is to **use the picture itself as the prompt** (an image prompt).

[T2I-Adapter](/deep-learning/en/t2i-adapter/) and [ControlNet](/deep-learning/en/controlnet/) provide **spatial** conditions: the condition map is aligned with the output pixels, and it controls where things go and what shape they have. IP-Adapter provides a **content and style** condition: the reference image does not need to be aligned with the output, and it controls what the result looks like. It works like this:

1. A frozen CLIP image encoder (see [the ViT and CLIP post, Section 4](/deep-learning/en/vit-clip/#4-clip)) extracts a global feature from the reference image and projects it into **4 image tokens**.
2. In every cross-attention of the U-Net (see [the neural network basics post, Section 12.2](/deep-learning/en/nn-basics/#122-u-net); for cross-attention see [the LDM post, Section 8.1](/deep-learning/en/latent-diffusion/#81-cross-attention-a-general-interface-for-conditions)), a **new pair of K, V projections** handles these 4 tokens. Their attention is **computed separately from the original text attention, and the two results are added**.
3. Only the projection layer and the new K, V projections are trained, about **22 million parameters** in total. The U-Net and both encoders stay frozen.

A trained IP-Adapter can be attached to fine-tuned versions of the same base model, and can be used together with text prompts, ControlNet and T2I-Adapter.

## References

This post mainly follows the original IP-Adapter paper [[1]](#ref-1) and the official repository [[2]](#ref-2). The Diffusers usage follows [[3]](#ref-3), and the weight files are in [[4]](#ref-4). Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] Main paper**: Ye et al. *IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models*. 2023. [arxiv.org/abs/2308.06721](https://arxiv.org/abs/2308.06721). Decoupled cross-attention, the image projection, the training data and the dropout rates all come from this paper (Sections 4 and 5).
- <a id="ref-2"></a>**[2] Official repository**: tencent-ailab/IP-Adapter [github.com/tencent-ailab/IP-Adapter](https://github.com/tencent-ailab/IP-Adapter). Training scripts and the implementations of variants such as Plus and FaceID.
- <a id="ref-3"></a>**[3] Diffusers documentation**: Hugging Face Diffusers: IP-Adapter [huggingface.co/docs/diffusers/en/using-diffusers/ip_adapter](https://huggingface.co/docs/diffusers/en/using-diffusers/ip_adapter). Loading, adjusting the scale and caching embeddings in [Section 8](#8-using-diffusers).
- <a id="ref-4"></a>**[4] Weights**: h94/IP-Adapter [huggingface.co/h94/IP-Adapter](https://huggingface.co/h94/IP-Adapter). The weight files listed in [Section 8.4](#84-common-weights).

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background: the problem, why the naive approach is not enough, why image tokens cannot just be squeezed in with text tokens | Image and text each compute their own attention, then the results are added |
| 2 | Notation | $$c_t$$, $$c_i$$, $$W_k', W_v'$$, $$\lambda$$, and which parameters are trained |
| 3 | What image prompting must solve, and how it differs from img2img, DreamBooth / LoRA and unCLIP | Train once, then use any reference image directly |
| 4 | Architecture and equations: image tokens, decoupled cross-attention, why decoupling is necessary | Shared Q, one softmax each for text and image, added with weight $$\lambda$$ |
| 5 | An exact layer-by-layer implementation on SD 1.5 (22.32M parameters), checked to equal the original model at λ = 0 | The residual must not be added a second time inside attention |
| 6 | Training: data, frozen parts, dropout, one training step | Reference image = target image; dropping the image means zeroing the embedding |
| 7 | Inference: λ, CFG, combining with text and spatial control | A large λ ignores the text |
| 8 | Using Diffusers: loading, adjusting the scale, combining with ControlNet, caching image embeddings | `load_ip_adapter`, `set_ip_adapter_scale` |
| 9 | Variants (Plus, Face, FaceID) and related methods | Same backbone; what changes is the feature of the reference image |
| 10–12 | Summary, self-check, key takeaways | |

### Prerequisites

- **CLIP image encoder**: encodes an image into a vector aligned with text, see [the ViT and CLIP post, Section 4](/deep-learning/en/vit-clip/#4-clip).
- **cross-attention**: every U-Net position uses a query to read the key / value of the text tokens, see [the LDM post, Section 8.1](/deep-learning/en/latent-diffusion/#81-cross-attention-a-general-interface-for-conditions).
- **softmax**: attention weights are normalized over all keys and sum to 1, see [the neural network basics post, Section 4.1](/deep-learning/en/nn-basics/#41-logits-and-softmax).
- **ControlNet and T2I-Adapter**: the same "freeze SD and add a small module" idea, but with spatial conditions, see [the ControlNet post](/deep-learning/en/controlnet/) and [the T2I-Adapter post](/deep-learning/en/t2i-adapter/).

## 1. Background

### 1.1 Prompting with a reference image: what problem does it solve

Text prompts leave a lot unsaid: the same sentence "a dog in a park" allows countless art styles, fur colors and compositions. If you have a picture, the easiest thing to do is to **let the model draw in the "feel" of that picture**: borrow its style, the person in it, or an object. The reference image and the output do not need to be aligned pixel by pixel. What gets transferred is semantics and style, that is, what the result looks like, not where things go (that is the job of spatial conditions such as ControlNet).

### 1.2 Why the naive approaches are not enough

- **img2img**: add noise to the reference image and denoise from there. What it keeps is pixel-level layout and color, not semantics and style.
- **Fine-tuning such as [DreamBooth](/deep-learning/en/lora/#81-how-dreambooth-works) or [LoRA](/deep-learning/en/lora/#4-the-lora-formula)**: fine-tune the model on a few images. This can learn very accurately, but every new person or style needs another round of training.
- **unCLIP, which retrains the whole model conditioned on image embeddings**: every base model has to be trained from scratch or fully fine-tuned, which is expensive.

There is also one more natural lightweight idea: leave the model alone, turn the image feature into a few tokens, append them to the text tokens, and run the original cross-attention. This has a subtler problem, which the next subsection covers. A side-by-side comparison of the first three approaches is in [Section 3.1](#31-several-ways-to-refer-to-an-image).

### 1.3 Image tokens cannot just be squeezed in with text tokens

IP-Adapter turns the reference image into 4 tokens for the U-Net cross-attention to read. The most direct way is to append them to the 77 text tokens, but then the two kinds of tokens compete for attention in the same softmax. IP-Adapter instead gives the image tokens their own key / value and their own softmax, and then adds the result to the text attention output with weight $$\lambda$$ ([Section 4.3](#43-decoupled-cross-attention), [Section 4.4](#44-why-decoupling-is-necessary)).

<figure class="ddpm-fig">
<svg viewBox="0 0 760 210" role="img" aria-label="Attention received by image tokens under concatenation and under decoupling">
  <text x="20" y="40" class="lane">Concatenation: 81 tokens share one softmax</text>
  <rect x="20" y="55" width="680" height="34" fill="#eef4ff" stroke="#2a6fdb"/>
  <rect x="666" y="55" width="34" height="34" fill="#fffbeb" stroke="#f79009"/>
  <text x="340" y="77" text-anchor="middle">77 text tokens: about 95%</text>
  <text x="705" y="106" text-anchor="end" class="sm" style="fill:#b54708">4 image tokens: about 5%</text>
  <text x="20" y="140" class="lane">Decoupling: two softmaxes, each normalized separately</text>
  <rect x="20" y="155" width="330" height="34" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="185" y="177" text-anchor="middle">Text attention: weights sum to 1</text>
  <text x="372" y="177" text-anchor="middle" class="lane">+ λ ×</text>
  <rect x="395" y="155" width="305" height="34" fill="#fffbeb" stroke="#f79009"/>
  <text x="547" y="177" text-anchor="middle">Image attention: weights also sum to 1</text>
</svg>
<figcaption>How one query distributes its attention (when the attention scores are about equal). With concatenation the image tokens get only a small share; with decoupling the image attention is normalized on its own, and λ directly controls its influence.</figcaption>
</figure>

### 1.4 What makes IP-Adapter clever, and what you should know after reading

The idea of IP-Adapter fits in one sentence: **image and text each compute their own attention, and the results are added at the end**. The reference image first goes through a frozen CLIP image encoder and becomes a few image tokens. In every cross-attention, the image tokens get their own trainable K, V; one softmax is computed decoupled from the text attention, and the result is added with strength $$\lambda$$. The base model and the encoders stay untouched, and only a small add-on is trained. After training once, any reference image can be used directly, and the adapter can be attached to different fine-tuned versions of the same base model. The overall structure is in [Section 4.1](#41-overall-data-flow).

After reading this post, you should be able to answer these questions: why CLIP image features can carry semantics and style but not details ([Section 3](#3-what-image-prompting-must-solve)); the equation of decoupled cross-attention and why decoupling is necessary ([Section 4](#4-architecture-and-equations)); how to implement and verify it exactly, layer by layer, on SD 1.5 ([Section 5](#5-an-exact-implementation-on-sd-15)); how to train and run inference ([Section 6](#6-training), [Section 7](#7-inference)); and how Diffusers is used and what the variants are ([Section 8](#8-using-diffusers), [Section 9](#9-variants-and-related-methods)).

## 2. Notation

| Symbol | Meaning | Code variable | Shape on SD 1.5 |
|---|---|---|---|
| $$e_{\text{img}}$$ | Global embedding from the CLIP image encoder (frozen) | `image_embeds` | `[B, 1024]` |
| $$W_p, b_p$$ and LayerNorm | Projection layer: image embedding → $$N$$ tokens (trained) | `ImageProjModel.proj`, `.norm` | $$W_p$$: $$(N \cdot 768) \times 1024$$ |
| $$N$$ | Number of image tokens | `num_tokens` | 4 (16 for Plus) |
| $$c_t$$ | Text tokens | `text` | `[B, 77, 768]` |
| $$c_i$$ | Image tokens | `image_tokens` / `image_proj(...)` | `[B, 4, 768]` |
| $$Z$$ | U-Net features at some layer, the input to the query | `x` | `[B, HW, C]`, $$C$$ is 320 / 640 / 1280 |
| $$W_q, W_k, W_v$$ | Projections of the original cross-attention (frozen) | `to_q`, `to_k`, `to_v` | |
| $$W_k', W_v'$$ | New image K, V projections, one pair per cross-attention (trained, initialized from $$W_k, W_v$$) | `to_k_ip`, `to_v_ip` | $$768 \to C$$ |
| $$\lambda$$ | Strength of the image prompt, 1 during training | `scale` / `set_ip_adapter_scale()` | scalar |
| $$d$$ | Dimension used to scale the attention | `head_dim` | Dimension of each head |

How this maps to the notation used across this series: this post follows the paper's notation, so the $$\sqrt d$$ in the attention equation corresponds to $$\sqrt{d_h}$$ used elsewhere in this series (the dimension of each head). The subscript $$t$$ in $$c_t$$ stands for text, not the timestep.

## 3. What image prompting must solve

### 3.1 Several ways to "refer to an image"

| Method | How it uses the reference image | Training needed? | Limitation |
|---|---|---|---|
| img2img | Add noise to the reference image and denoise from there | No | Keeps pixel-level **layout and color**; the larger the strength, the less is kept |
| DreamBooth / LoRA | Fine-tune the model on a few reference images | **Every new concept needs training** | A new person or style means a new training run |
| unCLIP (e.g. DALL·E 2) | Train the whole model conditioned on CLIP image embeddings | Train from scratch or fully fine-tune | Expensive, and a new base model means starting over |
| **IP-Adapter** | CLIP image feature → a new cross-attention branch | **Train once, then use any reference image directly** | Less faithful in detail than per-concept fine-tuning; spatial layout is not controlled |

The position of IP-Adapter is: like unCLIP, it works as soon as you give it an image; like ControlNet, it trains only an add-on module and keeps the base model frozen.

### 3.2 Why CLIP image features

The image encoder and the text encoder of CLIP are trained to be aligned, so its image embedding naturally encodes semantics such as what the picture shows and what style it has, rather than pixel details. The SD 1.5 version of IP-Adapter uses OpenCLIP **ViT-H/14** (see [the ViT and CLIP post, Section 3](/deep-learning/en/vit-clip/#3-vit)) and takes its final projected global image embedding (1024 dimensions).

This also sets the limits of IP-Adapter: **it sees what CLIP sees**. Semantics, style, color palette and rough composition get through; exact face identity, text and tiny patterns are easily lost, which is exactly what variants such as Plus and FaceID try to fix ([Section 9.1](#91-variants)).

> **Pitfalls**
>
> 1. **IP-Adapter is not img2img.** In img2img the reference image enters as the **starting point** of sampling; in IP-Adapter it enters as the **condition of cross-attention**. The former keeps pixel-level layout and color; the latter keeps semantics and style and does not keep layout.
> 2. **The image encoder must match the one used in training.** The SD 1.5 IP-Adapter uses ViT-H/14; the base SDXL version uses the larger ViT-bigG/14. With the wrong image encoder the embedding dimension may happen to match (so there is no error), but the semantics are completely misaligned.

## 4. Architecture and equations

### 4.1 Overall data flow

<figure class="ddpm-fig">
<svg viewBox="0 0 760 380" role="img" aria-label="Overall structure of IP-Adapter">
  <defs><marker id="ia" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
  <marker id="io" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#f79009"/></marker></defs>
  <text x="20" y="40" class="lane">Text branch (original)</text>
  <rect x="20" y="60" width="90" height="44" rx="7" fill="#fff" stroke="#475467"/><text x="65" y="80" text-anchor="middle">Text prompt</text><text x="65" y="96" text-anchor="middle" class="sm">"a dog …"</text>
  <rect x="130" y="60" width="120" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="190" y="80" text-anchor="middle">CLIP text encoder</text><text x="190" y="96" text-anchor="middle" class="sm">frozen</text>
  <rect x="270" y="60" width="110" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="325" y="80" text-anchor="middle">Text tokens</text><text x="325" y="96" text-anchor="middle" class="sm">77 × 768</text>
  <line x1="110" y1="82" x2="128" y2="82" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="250" y1="82" x2="268" y2="82" stroke="#475467" marker-end="url(#ia)"/>
  <text x="20" y="230" class="lane" style="fill:#b54708">Image branch (new)</text>
  <rect x="20" y="250" width="90" height="44" rx="7" fill="#fff" stroke="#475467"/><text x="65" y="270" text-anchor="middle">Image prompt</text><text x="65" y="286" text-anchor="middle" class="sm">reference</text>
  <rect x="130" y="250" width="120" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="190" y="270" text-anchor="middle">CLIP image encoder</text><text x="190" y="286" text-anchor="middle" class="sm">frozen · 1024-d</text>
  <rect x="270" y="250" width="110" height="44" rx="7" fill="#fffbeb" stroke="#f79009"/><text x="325" y="270" text-anchor="middle">Linear + LN</text><text x="325" y="286" text-anchor="middle" class="sm">→ 4 × 768</text>
  <line x1="110" y1="272" x2="128" y2="272" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="250" y1="272" x2="268" y2="272" stroke="#475467" marker-end="url(#ia)"/>
  <rect x="400" y="14" width="352" height="352" rx="10" fill="#eef4ff" stroke="#c7d7fe"/>
  <text x="412" y="40" class="lane">Each cross-attention in the U-Net (16)</text>
  <rect x="420" y="60" width="110" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="475" y="80" text-anchor="middle">K, V projections</text><text x="475" y="96" text-anchor="middle" class="sm">original · frozen</text>
  <rect x="420" y="155" width="110" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="475" y="175" text-anchor="middle">Q projection</text><text x="475" y="191" text-anchor="middle" class="sm">U-Net features · shared</text>
  <rect x="420" y="250" width="110" height="44" rx="7" fill="#fffbeb" stroke="#f79009"/><text x="475" y="270" text-anchor="middle">K′, V′ projections</text><text x="475" y="286" text-anchor="middle" class="sm">new · trainable</text>
  <line x1="380" y1="82" x2="418" y2="82" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="380" y1="272" x2="418" y2="272" stroke="#f79009" stroke-width="1.6" marker-end="url(#io)"/>
  <rect x="570" y="90" width="90" height="44" rx="7" fill="#fff" stroke="#475467"/><text x="615" y="117" text-anchor="middle">Attention</text>
  <rect x="570" y="220" width="90" height="44" rx="7" fill="#fff" stroke="#f79009"/><text x="615" y="247" text-anchor="middle">Attention</text>
  <line x1="530" y1="88" x2="568" y2="104" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="530" y1="170" x2="568" y2="122" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="530" y1="184" x2="568" y2="232" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="530" y1="266" x2="568" y2="250" stroke="#f79009" stroke-width="1.6" marker-end="url(#io)"/>
  <circle cx="690" cy="177" r="10" fill="#fff" stroke="#475467"/><text x="690" y="182" text-anchor="middle">+</text>
  <path d="M660,112 L690,112 L690,165" fill="none" stroke="#475467" marker-end="url(#ia)"/>
  <path d="M660,242 L690,242 L690,189" fill="none" stroke="#f79009" stroke-width="1.6" marker-end="url(#io)"/>
  <text x="696" y="222" class="sm" style="fill:#b54708">× λ</text>
  <line x1="700" y1="177" x2="744" y2="177" stroke="#475467" marker-end="url(#ia)"/>
  <text x="722" y="170" text-anchor="middle">Z</text>
  <text x="412" y="325" class="sm">K′, V′ are initialized from the text K, V weights</text>
  <text x="412" y="343" class="sm">Two separate softmaxes; λ = 0 gives the original model</text>
  <text x="20" y="330" class="sm">Orange: trainable (projection + 16 pairs of K′, V′, ~22M parameters)</text>
  <text x="20" y="348" class="sm">Everything else is frozen; the image embedding is computed once</text>
</svg>
<figcaption>The structure of IP-Adapter (redrawn from Figure 2 of the paper). Left: the frozen CLIP encoders; the image feature goes through a trainable projection layer and becomes 4 tokens. Right: any one cross-attention in the U-Net. Q is shared, text and image each have their own K, V, and the results of the two attentions are added with weight λ.</figcaption>
</figure>

### 4.2 Image tokens

The CLIP image encoder outputs a 1024-dimensional global embedding $$e_{\text{img}}$$. Using a 1024-dimensional vector directly in cross-attention would give only 1 token, which is too weak, so a linear layer first expands it into $$N = 4$$ tokens, followed by a LayerNorm (see [the neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-four-kinds-of-normalization)) [[1]](#ref-1):

$$
c_i = \operatorname{LN}\big(\operatorname{reshape}(W_p\, e_{\text{img}} + b_p)\big) \in \mathbb{R}^{N \times 768},\qquad W_p \in \mathbb{R}^{(N \cdot 768) \times 1024}
$$

768 is the dimension of the SD 1.5 text tokens (`cross_attention_dim`), so the image tokens have the same shape as the text tokens.

### 4.3 Decoupled cross-attention

In the original cross-attention, $$Z$$ is the U-Net feature at some layer (used as the query) and $$c_t$$ are the text tokens [[1]](#ref-1):

$$
Z' = \operatorname{Attention}(Q, K, V) = \operatorname{Softmax}\Big(\frac{Q K^\top}{\sqrt d}\Big) V,\qquad
Q = Z W_q,\ K = c_t W_k,\ V = c_t W_v
$$

IP-Adapter adds, **in the same layer**, another pair $$W_k', W_v'$$ used only by the image tokens. It **shares the same Q**, computes one separate attention, and adds the result:

$$
Z_{\text{new}} = \operatorname{Softmax}\Big(\frac{Q K^\top}{\sqrt d}\Big) V + \lambda \cdot \operatorname{Softmax}\Big(\frac{Q K'^\top}{\sqrt d}\Big) V',\qquad
K' = c_i W_k',\ V' = c_i W_v'
$$

$$W_q, W_k, W_v$$ are frozen. What is trained is only the new $$W_k', W_v'$$ in each cross-attention (initialized from $$W_k, W_v$$) and the projection layer above; $$\lambda$$ is 1 during training and set at inference (the shapes of all symbols are in [Section 2](#2-notation)). The SD 1.5 U-Net has 16 cross-attentions (6 in the encoder, 1 in the middle, 9 in the decoder), and each one gets a pair $$W_k', W_v'$$.

### 4.4 Why decoupling is necessary

The most direct idea is to append the 4 image tokens to the 77 text tokens, giving 81 tokens, and run the original cross-attention. The paper compares this approach, and it works clearly worse. There are two reasons [[1]](#ref-1):

1. **The projection is wrong.** The original $$W_k, W_v$$ were trained for text tokens and are now frozen. The image tokens can only rely on the small projection layer in front to "imitate" the distribution of text tokens so that $$W_k, W_v$$ can understand them, and this constraint is too tight. With decoupling, the image has its own trainable $$W_k', W_v'$$.
2. **The two kinds of tokens compete for attention in the same softmax** (see [the neural network basics post, Section 4.1](/deep-learning/en/nn-basics/#41-logits-and-softmax)). When concatenated, the attention weights are normalized over 81 tokens: whatever the image tokens take, the text tokens lose, so they squeeze each other, and there is no clean knob for the strength of the image. With decoupling, each softmax is normalized on its own, and $$\lambda$$ is the strength of the image branch.

The style adapter in the T2I-Adapter paper uses the concatenation approach (see [the T2I-Adapter post, Section 6.1](/deep-learning/en/t2i-adapter/#61-data-and-what-is-frozen)), and IP-Adapter can be seen as an improvement on it.

#### Worked example: how much attention image tokens get under concatenation

Suppose a query has about the same attention score for all tokens. With concatenation, the 81 tokens split the weight evenly, and the 4 image tokens together get only $$4 / 81 \approx 4.9\%$$, so the reference image has almost no effect. To make it matter, the scores of the image tokens would have to be far higher than those of the text, which in turn pushes the text out. With decoupling, the image attention weights are normalized over the 4 image tokens alone and sum to 1, and then are multiplied by $$\lambda$$: at $$\lambda = 0$$ it is exactly the original model, and at $$\lambda = 1$$ the image and the text contribute at the same order of magnitude.

### 4.5 Two initialization details

- **$$W_k', W_v'$$ are copied from $$W_k, W_v$$.** At the starting point the image branch and the text branch "speak the same language", so training only has to adjust from there, and it converges faster.
- **There is no zero initialization** (see [the neural network basics post, Section 6.2](/deep-learning/en/nn-basics/#62-zero-initialization-letting-a-new-module-start-by-doing-nothing)). Unlike the zero convolutions of ControlNet (see [the ControlNet post, Section 5.1](/deep-learning/en/controlnet/#51-zero-convolution)), the image branch changes the output from the very first step when $$\lambda = 1$$ (the check in [Section 5.2](#52-checks-parameter-count-and-λ--0) shows this directly). What guarantees that you can go back to the original model is $$\lambda = 0$$ at inference, not the initialization.

> **Pitfalls**
>
> 1. **The residual connection** (see [the neural network basics post, Section 10](/deep-learning/en/nn-basics/#10-residual-connections)) **lives in the Transformer** (see [the Transformer post, Section 3.1](/deep-learning/en/transformer-study/#31-the-transformer-flow-chart)) **block, not in attention.** The SD `BasicTransformerBlock` computes `x = attn2(norm2(x), context) + x`, and the cross-attention itself only returns $$Z_{\text{new}}$$. If you add the input $$x$$ again inside your own decoupled attention, the residual is added twice and the output drifts as a whole (the $$\lambda = 0$$ check will also fail).
> 2. **λ multiplies the attention output, not the image tokens.** If you first multiply $$c_i$$ by $$\lambda$$ and then compute $$K', V'$$, you change the shape of the attention distribution after the softmax, the strength is no longer linear in λ, and it is hard to predict how to tune it.

## 5. An exact implementation on SD 1.5

The code below plugs directly into the `SD15UNet` of [the Stable Diffusion post](/deep-learning/en/stable-diffusion/), and its structure matches the official `ip-adapter_sd15.bin` one to one.

#### A minimal version: concatenation vs decoupling

Compare the two approaches with random query, key and value:

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
d = 64
q = torch.randn(1, 1, d)                                  # a query at some U-Net position
k_txt, v_txt = torch.randn(1, 77, d), torch.randn(1, 77, d)   # 77 text tokens
k_img, v_img = torch.randn(1, 4, d), torch.randn(1, 4, d)     # 4 image tokens

# Concatenation: text and image tokens compete in one softmax
k_cat, v_cat = torch.cat([k_txt, k_img], 1), torch.cat([v_txt, v_img], 1)
w = torch.softmax(q @ k_cat.transpose(1, 2) / d ** 0.5, -1)
print(round(w[..., 77:].sum().item(), 3))                 # image tokens get little attention

# Decoupling: two separate softmaxes, added with weight λ
def decoupled(lam):
    z_txt = F.scaled_dot_product_attention(q, k_txt, v_txt)
    z_img = F.scaled_dot_product_attention(q, k_img, v_img)
    return z_txt + lam * z_img

z_text_only = F.scaled_dot_product_attention(q, k_txt, v_txt)
print(torch.equal(decoupled(0.0), z_text_only))           # True: λ = 0 gives the original
# λ = 1: the output changes clearly, so the image branch is working
print(round((decoupled(1.0) - z_text_only).norm().item(), 2))
```

### 5.1 The projection layer and decoupled cross-attention

```python
import math
import torch
import torch.nn as nn


class ImageProjModel(nn.Module):
    """CLIP global image embedding [B, 1024] -> 4 image tokens [B, 4, 768]"""
    def __init__(self, image_embed_dim=1024, cross_attention_dim=768, num_tokens=4):
        super().__init__()
        self.num_tokens, self.dim = num_tokens, cross_attention_dim
        self.proj = nn.Linear(image_embed_dim, num_tokens * cross_attention_dim)
        self.norm = nn.LayerNorm(cross_attention_dim)

    def forward(self, image_embeds):
        tokens = self.proj(image_embeds).view(-1, self.num_tokens, self.dim)   # [B, 4, 768]
        return self.norm(tokens)


class IPCrossAttention(nn.Module):
    """Decoupled cross-attention: same Q; text and image use their own K, V; add the results"""
    def __init__(self, base_attn, image_context_dim=768, num_tokens=4, scale=1.0):
        super().__init__()
        self.base = base_attn.requires_grad_(False)              # the original attn2 (frozen)
        dim = base_attn.to_q.out_features
        self.to_k_ip = nn.Linear(image_context_dim, dim, bias=False)   # W'_k (trainable)
        self.to_v_ip = nn.Linear(image_context_dim, dim, bias=False)   # W'_v (trainable)
        with torch.no_grad():                                    # init from the text W_k, W_v
            self.to_k_ip.weight.copy_(base_attn.to_k.weight)
            self.to_v_ip.weight.copy_(base_attn.to_v.weight)
        self.num_tokens, self.scale = num_tokens, scale

    def attend(self, q, k, v):
        b = self.base
        k, v = b.split_heads(k), b.split_heads(v)
        weights = (q @ k.transpose(-2, -1) / math.sqrt(b.head_dim)).softmax(dim=-1)
        return weights @ v                                       # [B, h, N, d]

    def forward(self, x, context):
        # context = [text tokens (77) ; image tokens (4)], split at the last num_tokens
        text, image = context[:, :-self.num_tokens], context[:, -self.num_tokens:]
        b = self.base
        q = b.split_heads(b.to_q(x))                             # shared Q, [B, h, N, d]
        out_text = self.attend(q, b.to_k(text), b.to_v(text))                # Attn(Q, K, V)
        # Attn(Q, K', V')
        out_image = self.attend(q, self.to_k_ip(image), self.to_v_ip(image))
        out = out_text + self.scale * out_image                  # Z = Z_text + λ·Z_image
        return b.to_out(out.transpose(1, 2).reshape(x.shape))    # no residual added here


def install_ip_adapter(unet, num_tokens=4, scale=1.0):
    """Replace attn2 in every BasicTransformerBlock of SD15UNet; return the new modules"""
    unet.requires_grad_(False)
    new = []
    for m in unet.modules():
        if isinstance(m, BasicTransformerBlock):
            m.attn2 = IPCrossAttention(m.attn2, num_tokens=num_tokens, scale=scale)
            new.append(m.attn2)
    return new


def set_ip_scale(unet, scale):
    for m in unet.modules():
        if isinstance(m, IPCrossAttention):
            m.scale = scale
```

The way the U-Net is called does not change: the image tokens are appended after the text tokens as one `context`, and each `IPCrossAttention` splits it at the last 4 positions itself. The official implementation (and the `IPAdapterAttnProcessor` of Diffusers) passes them the same way.

### 5.2 Checks: parameter count and λ = 0

```python
torch.manual_seed(0)
unet = SD15UNet().eval()
z, t = torch.randn(1, 4, 16, 16), torch.tensor([500])
text = torch.randn(1, 77, 768)
with torch.no_grad():
    ref = unet(z, t, text)                                       # original model, text only

proj = ImageProjModel()
layers = install_ip_adapter(unet)
n_train = sum(p.numel() for p in proj.parameters()) + \
          sum(p.numel() for m in layers for p in m.parameters() if p.requires_grad)
print(len(layers), n_train)                                      # 16 22319616 (paper: ~22M)

image_tokens = proj(torch.randn(1, 1024))                        # -> [1, 4, 768]
context = torch.cat([text, image_tokens], dim=1)                 # [1, 81, 768]
with torch.no_grad():
    set_ip_scale(unet, 0.0)
    assert torch.allclose(unet(z, t, context), ref, atol=1e-5)   # λ = 0: equals the original
    set_ip_scale(unet, 1.0)
    print((unet(z, t, context) - ref).abs().mean() > 0)          # tensor(True): λ = 1 matters
```

The parameter count broken down:

| Part | Parameters |
|---|---|
| Projection layer `Linear(1024, 3072)` + `LayerNorm(768)` | 3,150,336 |
| 16 pairs of $$W_k', W_v'$$ (`768 → 320/640/1280`, no bias) | 19,169,280 |
| Total | **22,319,616** |

That is only 2.6% of the U-Net (860M), much smaller than T2I-Adapter (77M) and ControlNet (360M).

> **Pitfalls**
>
> 1. **The split position must match the concatenation.** Here the convention is that the image tokens are the last `num_tokens`. If you put them in front when concatenating, or the Plus version uses 16 tokens while this code still says 4, there is no error, but the K, V of text and image get misaligned.
> 2. **The negative CFG branch also has image tokens.** The unconditional branch uses the tokens obtained by passing an **all-zero image embedding** through the projection layer (consistent with "dropping the image" in training, see [Section 6.2](#62-dropout)), not by simply removing these 4 tokens. See CFG in [the DDPM post, Section 10.2](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg).

## 6. Training

### 6.1 Data and setup

- Data: about 10 million image-text pairs (subsets of LAION-2B and COYO-700M). **The reference image is the target image itself**, so no paired "reference image → result image" data is needed [[1]](#ref-1).
- Base model: SD 1.5, with OpenCLIP ViT-H/14 as the image encoder; both are frozen, and so is the text encoder.
- Resolution 512, AdamW (see [the neural network basics post, Section 7.1](/deep-learning/en/nn-basics/#71-from-sgd-to-adamw)), learning rate $$10^{-4}$$, weight decay 0.01, about 1 million steps on 8 V100 GPUs (batch size 8 per GPU).

"Reference image = target image" looks like learning to copy, but the global CLIP embedding keeps only semantics and style and throws away most spatial detail. So what the model learns is "generate according to this semantics and style", not a pixel-by-pixel copy.

### 6.2 Dropout

To make CFG possible at inference, the conditions are dropped with small probabilities during training:

| Case | Probability | What is done |
|---|---|---|
| Drop text only | 0.05 | Replace the caption with an empty string |
| Drop image only | 0.05 | Set the CLIP image embedding to zero |
| Drop both | 0.05 | Drop both |
| Keep both | 0.85 | |

### 6.3 One training step

This uses the modules of [Section 5.1](#51-the-projection-layer-and-decoupled-cross-attention). `unet` is an `SD15UNet` that has already gone through `install_ip_adapter`; `vae`, the text encoder and the image encoder are all frozen. The image encoder can be the `CLIPVisionModelWithProjection` from `transformers`, whose `.image_embeds` is the 1024-dimensional global embedding:

```python
import torch
import torch.nn.functional as F


def ip_adapter_training_step(batch, vae, text_encoder, image_encoder, unet, image_proj,
                             noise_scheduler, empty_text):
    # batch["pixel_values"]: target image [B, 3, 512, 512], range [-1, 1]
    # batch["clip_images"]: the same image preprocessed for CLIP [B, 3, 224, 224]
    # batch["input_ids"]: [B, 77]; empty_text: text tokens of the empty string [1, 77, 768]
    B = batch["pixel_values"].shape[0]
    with torch.no_grad():
        latents = vae.encode(batch["pixel_values"]).latent_dist.sample()
        latents = latents * vae.config.scaling_factor            # 0.18215
        text = text_encoder(batch["input_ids"])[0]                # [B, 77, 768]
        image_embeds = image_encoder(batch["clip_images"]).image_embeds   # [B, 1024]

    # Dropout from Section 6.2: r < 0.05 drops the image, 0.05-0.10 drops the text,
    # 0.10-0.15 drops both
    r = torch.rand(B, device=latents.device)
    drop_image = (r < 0.05) | ((r >= 0.10) & (r < 0.15))
    drop_text = (r >= 0.05) & (r < 0.15)
    image_embeds = torch.where(drop_image[:, None], torch.zeros_like(image_embeds),
                               image_embeds)
    text = torch.where(drop_text[:, None, None], empty_text.expand_as(text), text)

    noise = torch.randn_like(latents)
    t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (B,),
                      device=latents.device)
    noisy = noise_scheduler.add_noise(latents, noise, t)

    context = torch.cat([text, image_proj(image_embeds)], dim=1)  # [B, 81, 768]
    pred = unet(noisy, t, context)                                # frozen, but no no_grad
    return F.mse_loss(pred.float(), noise.float())
```

The optimizer contains only `image_proj.parameters()` and the `to_k_ip` and `to_v_ip` of every `IPCrossAttention`.

> **Pitfalls**
>
> 1. **"Dropping the image" means zeroing the embedding, not removing the tokens.** An all-zero embedding through the Linear layer gives the bias $$b_p$$, and then through LayerNorm gives $$\operatorname{LN}(b_p)$$, which is still 4 fixed tokens (in general not equal to the LayerNorm bias $$\beta$$). The negative CFG branch at inference must be obtained in the same way, otherwise training and inference do not match.
> 2. **CLIP preprocessing and VAE** (see [the VAE post, Section 4](/deep-learning/en/generative-models-1-vae/#4-the-vae-derivation)) **preprocessing are two separate pipelines.** The input to the VAE is in $$[-1, 1]$$ at 512×512; the input to CLIP is normalized with CLIP's mean and variance at 224×224. Feeding the VAE input directly to CLIP raises no error, but the embedding is wrong.
> 3. **A frozen base model does not mean the U-Net forward pass can use no_grad.** Gradients have to flow through the frozen U-Net to reach $$W_k', W_v'$$ and the projection layer.

## 7. Inference

### 7.1 λ and CFG

There are two strengths at inference:

- **λ** (set with `pipe.set_ip_adapter_scale()` in Diffusers): the strength of the image prompt, multiplied onto the attention output of the image branch.
- **The CFG weight $$w$$** (`guidance_scale`): the positive branch has both text and image conditions, and the negative branch is the empty text + an all-zero image embedding:

$$
\hat\epsilon = \epsilon_\theta(z_t, \varnothing_t, \varnothing_i) + w\,\big(\epsilon_\theta(z_t, c_t, c_i) - \epsilon_\theta(z_t, \varnothing_t, \varnothing_i)\big)
$$

Rules of thumb:

| Usage | λ | Text |
|---|---|---|
| Image prompt only (generate "variations" of the reference) | 1.0 | Empty string |
| Image + text (style from the reference, content from the text) | about 0.5 | Write normally |
| Borrow just a bit of style or color | 0.2–0.4 | Write normally |

When λ is too large, the text has almost no effect (the information in the image tokens is much more specific than in the text). This is the most common "ignores the prompt" problem of IP-Adapter, and lowering λ fixes it.

### 7.2 Using it together with spatial control

IP-Adapter changes cross-attention, while ControlNet and T2I-Adapter change convolutional features and skip connections. **They act at different places in the U-Net, so you can attach all of them at once**, with independent strengths:

| Combination | Effect |
|---|---|
| IP-Adapter + text | Style from the reference image, content from the text |
| IP-Adapter + ControlNet / T2I-Adapter (pose, depth, edges) | Appearance from the reference image, structure from the condition map |
| IP-Adapter + LoRA | Usually stackable; when both change the style, lower each strength |

Also, because the base model is frozen, the same IP-Adapter can usually be used directly on community fine-tuned versions of the same base model (for example the many realistic and anime fine-tunes of SD 1.5).

> **Pitfalls**
>
> 1. **The image embedding needs to be computed only once per generation.** The CLIP encoder does not depend on $$z_t$$ or $$t$$, so the image tokens stay the same during the whole sampling process. For batch generation, or when one reference image goes with several prompts, cache the embedding ([Section 8.3](#83-caching-image-embeddings)).
> 2. **The background of the reference image is "learned" too.** The CLIP embedding is the semantics of the whole image, so the background, frames and text watermarks in the reference image all affect the result. If you want only the subject, crop the reference image to the subject first.

## 8. Using Diffusers

### 8.1 Loading and generating

```python
import torch
from diffusers import StableDiffusionPipeline
from diffusers.utils import load_image

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16).to("cuda")
pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")
pipe.set_ip_adapter_scale(0.6)                       # λ

ref = load_image("reference.png")
out = pipe(
    prompt="a cat sitting on a sofa, best quality",
    negative_prompt="blurry, low quality",
    ip_adapter_image=ref,
    num_inference_steps=30,
    guidance_scale=7.5,
    generator=torch.Generator("cpu").manual_seed(0),
).images[0]
```

`load_ip_adapter` also loads the image encoder (`models/image_encoder` in the same repository, which is ViT-H/14) and replaces the U-Net cross-attentions with the decoupled version, which is exactly what [Section 5](#5-an-exact-implementation-on-sd-15) did. `pipe.unload_ip_adapter()` unloads it and restores the original model [[3]](#ref-3).

### 8.2 Using it together with ControlNet

```python
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=controlnet,
    torch_dtype=torch.float16,
).to("cuda")
pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")
pipe.set_ip_adapter_scale(0.7)

out = pipe(
    prompt="best quality",
    image=canny_image,                   # structure: from ControlNet
    ip_adapter_image=ref,                # appearance: from IP-Adapter
    controlnet_conditioning_scale=1.0,
    num_inference_steps=30,
).images[0]
```

The T2I-Adapter pipeline also supports `load_ip_adapter`, used the same way.

### 8.3 Caching image embeddings

```python
image_embeds = pipe.prepare_ip_adapter_image_embeds(
    ip_adapter_image=ref, ip_adapter_image_embeds=None, device="cuda",
    num_images_per_prompt=1, do_classifier_free_guidance=True)    # incl. the all-zero negative

for prompt in ["a cat on a sofa", "a cat in the snow", "a cat in a spaceship"]:
    out = pipe(prompt=prompt, ip_adapter_image_embeds=image_embeds,
               num_inference_steps=30).images[0]
```

The embeddings can be saved to a file and loaded directly next time, which saves running the CLIP image encoder every time.

### 8.4 Common weights

The SD 1.5 versions in the `h94/IP-Adapter` repository [[4]](#ref-4):

| Weight | Image feature | Number of tokens | Good for |
|---|---|---|---|
| `ip-adapter_sd15.bin` | CLIP global embedding | 4 | General use: style, semantics, overall appearance |
| `ip-adapter_sd15_light.bin` | CLIP global embedding | 4 | A "lighter" image influence; the text takes effect more easily |
| `ip-adapter-plus_sd15.bin` | CLIP patch features + resampler | 16 | Closer to the details of the reference image |
| `ip-adapter-plus-face_sd15.bin` | Same, trained on cropped faces | 16 | Face references |

The FaceID series lives in a separate repository and needs an extra face recognition model and a LoRA ([Section 9.1](#91-variants); for LoRA see [the LoRA post, Section 4](/deep-learning/en/lora/#4-the-lora-formula)). The SDXL weights are in the `sdxl_models` directory of the same repository.

> **Pitfalls**
>
> 1. **The Plus versions must match the output of the image encoder.** Plus uses the patch features of CLIP's second-to-last layer, not the global embedding. Diffusers handles this automatically based on the weights, but when you write your own training or inference code you have to change the input.
> 2. **With IP-Adapter you can also give a negative image.** In `ip_adapter_image_embeds` the negative branch is an all-zero embedding by default; you can also replace it with the embedding of a picture of a "style you do not want", which works like a negative prompt.

## 9. Variants and related methods

### 9.1 Variants

| Variant | What changed | What it solves |
|---|---|---|
| **IP-Adapter Plus** | Uses the CLIP patch features (257 tokens) and compresses them into 16 tokens with a Perceiver-style resampler | The global embedding loses detail; Plus stays closer to the reference image |
| **Plus-Face / Full-Face** | Same structure, trained on cropped face images | Face references |
| **FaceID** | The image feature is replaced by the identity embedding of a face recognition model (InsightFace), plus a LoRA on the U-Net | CLIP embeddings are not sensitive to whether it is the same person; the identity embedding encodes identity specifically |
| **FaceID-Plus** | Identity embedding + CLIP face features | Keeps both identity and facial appearance |
| **SDXL version** | Base model SDXL, `cross_attention_dim` 2048 | Higher resolution; the base version uses ViT-bigG and the Plus version uses ViT-H |

The backbone of the structure (decoupled cross-attention + projection layer) does not change; what changes is "which feature represents the reference image" and "how many tokens it becomes" [[2]](#ref-2).

### 9.2 Related methods

| Method | Relation to IP-Adapter |
|---|---|
| The style adapter of T2I-Adapter | CLIP image features are appended to the text tokens and share K, V; IP-Adapter makes this decoupled |
| GLIGEN | Adds a **gated** new attention layer in the Transformer block, whose input is grounding tokens of "box + text/image"; it controls which thing goes in which box |
| DreamBooth / LoRA / Textual Inversion | Train once per new concept; higher fidelity, but not "works as soon as you give an image" |
| Prompt-to-Prompt | No training; only manipulates the cross-attention maps to edit an existing generation |

### 9.3 Putting it next to T2I-Adapter and ControlNet

| | ControlNet | T2I-Adapter | IP-Adapter |
|---|---|---|---|
| Condition | Spatial map (aligned) | Spatial map (aligned) | Reference image (not aligned) |
| What it controls | Structure | Structure | Content, style |
| Where it is injected | Skip + middle block | Inside the encoder blocks | Every cross-attention |
| Trainable parameters (SD 1.5) | 361M | 77M | 22M |
| Extra forward pass per generation | Once per step | Once | Once (CLIP encoder) |
| Return to the original model | Strength 0 | Strength 0 | λ = 0 |

## 10. Summary

| Stage | What is done | Key points |
|---|---|---|
| Image feature | Frozen CLIP image encoder → 1024-d global embedding → Linear + LayerNorm → 4 tokens | Computed once per generation |
| Injection | Every cross-attention gets a pair $$W_k', W_v'$$ and shares Q: $$Z = \operatorname{Attn}(Q, K, V) + \lambda \operatorname{Attn}(Q, K', V')$$ | The two softmaxes are computed separately (decoupled) |
| Initialization | $$W_k', W_v'$$ copy the text $$W_k, W_v$$ | Not zero initialization; $$\lambda = 1$$ has an effect from the first step |
| Training | Reference image = target image; train only the projection layer and 16 pairs of K′, V′ (22.32M parameters on SD 1.5) | Text, image, and both are each dropped with probability 0.05 |
| Inference | $$\lambda$$ sets the strength of the reference image; the negative CFG branch uses an all-zero image embedding | $$\lambda = 0$$ recovers the original model exactly |
| Combination | Use together with text, ControlNet and T2I-Adapter | The reference image decides "what it looks like", the condition map decides "how it is laid out" |
| Variants | Plus (patch features + resampler, 16 tokens), Face, FaceID (face recognition embedding + LoRA) | Same backbone structure |

## 11. Self-check

1. What is the essential difference between the conditions of IP-Adapter and those of ControlNet and T2I-Adapter?
2. Why project the global CLIP embedding into 4 tokens instead of using it directly as 1 token?
3. Why can't the image tokens simply be appended to the text tokens? In the background section, how much attention do the image tokens get under concatenation?
4. What is the equation of decoupled cross-attention? Which parameters are new and trainable?
5. Why are the new $$W_k', W_v'$$ initialized from the text $$W_k, W_v$$?
6. Why is the output at $$\lambda = 0$$ exactly the same as the original model? How does this differ from the zero initialization of ControlNet?
7. Why is the reference image the target image itself in training? Does this make the model learn only to "copy"?
8. In the negative CFG branch at inference, how is the image condition given?
9. What happens when $$\lambda$$ is increased or decreased?
10. Why can the same IP-Adapter be attached to various fine-tuned versions of the same base model?

<details markdown="1">
<summary>Answers</summary>

1. ControlNet and T2I-Adapter provide spatial conditions aligned with the output pixels, and control structure (where things go and what shape they have). IP-Adapter provides the content and style of the reference image, does not require alignment, and controls "what it looks like".
2. With one token, cross-attention has only one option in its softmax, so the weight is always 1, which is too weak. After projecting into 4 tokens, different positions of the U-Net can read different aspects of the reference image.
3. The frozen text $$W_k, W_v$$ do not suit image tokens, and the two kinds of tokens squeeze each other in the same softmax: with similar scores, the 4 image tokens get only about $$4/81 \approx 4.9\%$$.
4. $$Z = \operatorname{Attn}(Q, K, V) + \lambda \operatorname{Attn}(Q, K', V')$$ with $$K' = c_i W_k'$$ and $$V' = c_i W_v'$$. The new, trainable parts are the projection layer and the $$W_k', W_v'$$ in every cross-attention.
5. It lets the image branch start from a point where it already "reads tokens the same way as the text branch", so the projection layer only has to map the image feature into a space similar to text tokens, and training is faster.
6. At $$\lambda = 0$$ the second term is 0, and what remains is exactly the text cross-attention of the original model, whose parameters are all frozen. The difference is that the zero convolutions of ControlNet make the output equal to the original model at the start of training; IP-Adapter is not zero-initialized, and with $$\lambda = 1$$ in training it changes the output from the first step.
7. This needs no extra paired data, and any image-text pair can be used. The model receives the global CLIP embedding (low-dimensional, with pixel details thrown away), so it can only learn to "generate images with semantics and style close to the reference", not to copy pixel by pixel. The random dropout of text and image also forces it to use both conditions.
8. Use an all-zero image embedding, consistent with "dropping the image condition" in training.
9. Larger: the result looks more like the reference but follows the text prompt less. Smaller: it follows the text more and the reference has less influence. Use about 1 for the image prompt only, about 0.5 for image plus text, and 0.2–0.4 to borrow just a bit of style (Section 7.1).
10. During training the base model is frozen, and IP-Adapter learns only "how to feed image features into cross-attention". The cross-attention structure and feature space of fine-tuned versions of the same base model (style models, LoRA) are largely the same, so it can be attached directly.

</details>

## 12. Key takeaways

- IP-Adapter uses the reference image as a prompt: frozen CLIP image encoder → global embedding → Linear + LayerNorm → 4 image tokens.
- Every cross-attention gets a new pair $$W_k', W_v'$$ (initialized from the text $$W_k, W_v$$), shares Q, computes attention separately from the text, and adds the results: $$Z = \operatorname{Attn}(Q, K, V) + \lambda \operatorname{Attn}(Q, K', V')$$.
- Why decouple: the frozen text K, V do not suit image tokens, and two kinds of tokens in one softmax squeeze each other.
- On SD 1.5 only 22.32M parameters are trained; $$\lambda = 0$$ recovers the original model exactly, but the initialization is not zero, and $$\lambda = 1$$ has an effect from the first step.
- Training uses reference image = target image, and text, image, and both are each dropped with probability 0.05. Dropping the image means zeroing the embedding, and the negative CFG branch at inference uses an all-zero embedding as well.
- At inference a larger λ looks more like the reference and follows the text less. IP-Adapter acts at a different place from ControlNet / T2I-Adapter, so they combine directly into "appearance from the reference + structure from the condition map".
- Pitfalls: the residual is added only once, in the Transformer block, so do not add it again inside decoupled attention; λ multiplies the attention output, not the image tokens; the image encoder and CLIP preprocessing must match training; the split position and number of image tokens must match the concatenation.
