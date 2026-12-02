---
date: 2026-11-28 03:33:00 -0800
tags: [Transformer, ViT, CLIP, Multimodal]
keywords: >-
  ViT, Vision Transformer, patch embedding, CLIP, contrastive learning, InfoNCE, zero-shot classification, SigLIP, PyTorch.
summary: >-
  ViT splits an image into patches and feeds them as tokens to a standard Transformer. CLIP trains an image encoder and a text encoder contrastively on 400M image-text pairs, enabling zero-shot classification from text. This post covers both models, verified PyTorch implementations, FashionMNIST experiments, and CLIP's role in Stable Diffusion, IP-Adapter and LLaVA.
layout: note
lang: en
title: "ViT and CLIP: images as tokens, and vision supervised by text"
description: "Vision Transformer and CLIP from scratch: why they exist, patch embedding, CLS token and position embeddings, data size versus inductive bias, the two-tower contrastive model with a learned temperature, zero-shot classification, verified PyTorch implementations, FashionMNIST experiments, and how CLIP is used in Stable Diffusion, IP-Adapter and LLaVA."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;fill:#475467}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# ViT and CLIP: images as tokens, and vision supervised by text

ViT cuts an image into patches and feeds each patch to a Transformer as a token (see [the Transformer post, Section 3.1](/deep-learning/en/transformer-study/#31-the-transformer-flow-chart)). The later [DiT](/deep-learning/en/dit/) post builds on this idea. The [Stable Diffusion](/deep-learning/en/stable-diffusion/) post uses CLIP's text encoder, and the [IP-Adapter](/deep-learning/ip-adapter/) post uses CLIP's image encoder. These two models are the foundation of much of today's vision and multimodal work, and this post walks through both of them in full.

- **ViT** (Vision Transformer, Dosovitskiy et al., 2021) [[1]](#ref-1): applies the NLP Transformer encoder to image classification almost without modification. It showed that convolution is not required for vision models: given enough data, a Transformer beats a CNN.
- **CLIP** (Contrastive Language-Image Pre-training, Radford et al., 2021) [[2]](#ref-2): an image encoder (a ViT or a ResNet) plus a text encoder (a Transformer), trained with contrastive learning on 400 million web image-text pairs so that the vectors of matching images and texts end up close together. After training, no labeled examples are needed: you write down the class names and classify (zero-shot classification). Both of its encoders are also widely reused in generative and multimodal models.

This post follows the notation of the ViT paper: patch size $$p$$, number of tokens $$N$$, hidden dimension $$D$$, number of layers $$L$$, batch size $$B$$ (see [Section 2](#2-notation) for the correspondence). The later [DiT](/deep-learning/en/dit/) post follows the notation used here.

## References

This post mainly follows the original ViT paper [1] and the original CLIP paper [2]; for CLIP's implementation details we check against the official code [3]. DeiT [4] is used to explain how to train ViT on small data, and the OpenCLIP scaling study [5] and SigLIP [6] are used for the follow-up work in [Section 6](#6-further-developments). Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] ViT**: Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR 2021. [arxiv.org/abs/2010.11929](https://arxiv.org/abs/2010.11929). Patch embedding, [CLS], position embeddings, model configurations and the data-size experiments all come from this paper.
- <a id="ref-2"></a>**[2] CLIP**: Radford et al. *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021. [arxiv.org/abs/2103.00020](https://arxiv.org/abs/2103.00020). The two-tower structure, the contrastive loss, zero-shot classification, prompt engineering and the robustness experiments all come from this paper.
- <a id="ref-3"></a>**[3] Official CLIP code**: [openai/CLIP](https://github.com/openai/CLIP). `clip/model.py` contains the whole model, and the implementation in this post follows it module by module.
- <a id="ref-4"></a>**[4] DeiT**: Touvron et al. *Training data-efficient image transformers & distillation through attention*. ICML 2021. [arxiv.org/abs/2012.12877](https://arxiv.org/abs/2012.12877). Trains ViT using only ImageNet-1k, relying on strong data augmentation and distillation.
- <a id="ref-5"></a>**[5] OpenCLIP scaling**: Cherti et al. *Reproducible scaling laws for contrastive language-image learning*. CVPR 2023. [arxiv.org/abs/2212.07143](https://arxiv.org/abs/2212.07143). Reproduces and scales up CLIP on the public LAION data; the code is [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip).
- <a id="ref-6"></a>**[6] SigLIP**: Zhai et al. *Sigmoid Loss for Language Image Pre-Training*. ICCV 2023. [arxiv.org/abs/2303.15343](https://arxiv.org/abs/2303.15343). Replaces the softmax contrastive loss with a pairwise sigmoid loss.

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background: the problems ViT and CLIP set out to solve | From vision models before 2020 to supervising with natural language, and where both sit in generative models |
| 2 | Notation | Follows the ViT paper's $$D$$ and $$N$$, and how they map to the site-wide notation |
| 3 | ViT: patch embedding, [CLS], position embeddings, the Transformer block, full code and verification, model configurations | Patch embedding is just a convolution with $$k = s = p$$; the implementation matches torchvision's output exactly |
| 4 | CLIP: two-tower structure, text encoder, symmetric contrastive loss, learnable temperature, zero-shot classification and prompt ensembling, code and verification | Symmetric InfoNCE, $$1/\tau \le 100$$; parameter counts match the official model |
| 5 | Experiments (FashionMNIST): ViT versus CNN across data sizes, what the position embeddings learn, a mini CLIP | CNN is better on small data; 1D position embeddings learn 2D structure; classification is learned from image-text pairing alone |
| 6 | Further developments: OpenCLIP, SigLIP, EVA-CLIP, and how CLIP is used in generative models | SigLIP uses a pairwise sigmoid loss; SD, IP-Adapter and LLaVA use different outputs of CLIP |
| 7–9 | Summary, self-check, key takeaways | |

### Prerequisites

- **Transformer encoder**: self-attention, multi-head attention, LayerNorm (see [the neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-four-kinds-of-normalization)), residual connections (see [the neural network basics post, Section 10](/deep-learning/en/nn-basics/#10-residual-connections)) and the feed-forward network. See [the Transformer post](/deep-learning/en/transformer-study/). ViT uses only the encoder. CLIP's text encoder also has an encoder structure, but with a causal mask added (each token sees only itself and the tokens before it; see [the LLM basics post, Section 5.2](/deep-learning/llm-basics/#52-因果掩码)).
- **Patchify**: flatten each $$p \times p$$ block and map it linearly to one token, which is equivalent to a convolution whose kernel size and stride are both $$p$$. See [the DiT post, Section 4.1](/deep-learning/en/dit/#41-patchify).
- **Where CLIP sits in generative models**: SD 1.x uses the text encoder of CLIP ViT-L/14 to turn a prompt into a $$77 \times 768$$ array of vectors (see [the Stable Diffusion post, Section 3](/deep-learning/en/stable-diffusion/#3-text-encoding-tokenizer--clip)); IP-Adapter uses the CLIP image encoder to extract features from a reference image (see [the IP-Adapter post, Section 4](/deep-learning/ip-adapter/#4-结构和公式)). This post explains how these two encoders are trained and why their vectors "understand" what is in a picture.
- **Cross-entropy** (see [the neural network basics post, Section 4.2](/deep-learning/en/nn-basics/#42-cross-entropy-and-one-hot)) **and softmax** (see [the neural network basics post, Section 4.1](/deep-learning/en/nn-basics/#41-logits-and-softmax)): CLIP's loss treats each row (and each column) of the similarity matrix as a classification problem and applies cross-entropy.

## 1. Background
This section covers the problem that ViT and CLIP each set out to solve, and what each does about it. Readers who already know both models can go straight to [Section 0](#0-roadmap) and start from the notation in [Section 2](#2-notation).

### 1.1 Why ViT exists

#### 1.1.1 Vision models before ViT

From AlexNet in 2012 to 2020, the backbone of almost every image classification, detection and segmentation model was a CNN (VGG, ResNet, EfficientNet and so on). Over the same period, NLP switched entirely to the Transformer after 2017, and the BERT and GPT paradigm appeared: pretrain on huge amounts of data, then transfer to downstream tasks, with larger models giving better results.

Vision also tried to bring attention in, in roughly two ways:

- **Adding attention modules to a CNN**: for example Non-local Networks, SENet, or replacing some of ResNet's convolutions with self-attention. The backbone is still a CNN.
- **Self-attention directly on pixels**: treat every pixel as a token. A $$224 \times 224$$ image has 50176 pixels, so the global attention matrix has about 2.5 billion entries, which is too expensive to compute. So one can only use local-window or sparse attention (such as Stand-Alone Self-Attention and Axial Attention), which needs specialized implementations, runs slowly on hardware and does not scale well.

#### 1.1.2 What ViT does

ViT [[1]](#ref-1) starts from the idea of **changing the Transformer as little as possible**, and reusing NLP's models and training infrastructure directly:

1. Cut a $$224 \times 224$$ image into $$16 \times 16$$ blocks, giving $$14 \times 14 = 196$$ patches. The sequence length drops from 50176 to 196, so global attention becomes affordable.
2. Flatten each patch into a $$16 \times 16 \times 3 = 768$$-dimensional vector and map it linearly to one token, the counterpart of a word in NLP. This is what the paper's title, *An Image is Worth 16x16 Words*, refers to.
3. Prepend a learnable [CLS] token to the sequence (as in BERT), add learnable position embeddings, feed everything into a standard Transformer encoder, and classify from the output at [CLS].

Apart from the patch-cutting step, nothing in the model is designed specifically for images.

#### 1.1.3 Inductive bias and data size

A CNN's structure builds in two priors about images (**inductive biases**):

- **Locality**: a convolution kernel looks only at neighboring pixels, so "adjacent pixels are correlated" does not need to be learned;
- **Translation equivariance**: the same kernel is shared across all positions, so "an edge is an edge wherever it appears" does not need to be learned.

ViT has almost none of these priors: only the patch-cutting step uses the 2D structure, the position embeddings are learned from random initialization, and all spatial relations between patches must be learned from data.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="A convolution sees only a local neighborhood, while in self-attention every token sees the whole image from the first layer">
  <defs><marker id="ah1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#2b6cb0"/></marker></defs>
  <text x="190" y="22" text-anchor="middle">Convolution (CNN)</text>
  <g transform="translate(80,40)">
    <g stroke="#d0d5dd" fill="#f8fafc">
      <rect x="0" y="0" width="28" height="28"/><rect x="28" y="0" width="28" height="28"/><rect x="56" y="0" width="28" height="28"/><rect x="84" y="0" width="28" height="28"/><rect x="112" y="0" width="28" height="28"/><rect x="140" y="0" width="28" height="28"/><rect x="168" y="0" width="28" height="28"/>
      <rect x="0" y="28" width="28" height="28"/><rect x="28" y="28" width="28" height="28"/><rect x="56" y="28" width="28" height="28"/><rect x="84" y="28" width="28" height="28"/><rect x="112" y="28" width="28" height="28"/><rect x="140" y="28" width="28" height="28"/><rect x="168" y="28" width="28" height="28"/>
      <rect x="0" y="56" width="28" height="28"/><rect x="28" y="56" width="28" height="28"/><rect x="56" y="56" width="28" height="28"/><rect x="84" y="56" width="28" height="28"/><rect x="112" y="56" width="28" height="28"/><rect x="140" y="56" width="28" height="28"/><rect x="168" y="56" width="28" height="28"/>
      <rect x="0" y="84" width="28" height="28"/><rect x="28" y="84" width="28" height="28"/><rect x="56" y="84" width="28" height="28"/><rect x="84" y="84" width="28" height="28"/><rect x="112" y="84" width="28" height="28"/><rect x="140" y="84" width="28" height="28"/><rect x="168" y="84" width="28" height="28"/>
      <rect x="0" y="112" width="28" height="28"/><rect x="28" y="112" width="28" height="28"/><rect x="56" y="112" width="28" height="28"/><rect x="84" y="112" width="28" height="28"/><rect x="112" y="112" width="28" height="28"/><rect x="140" y="112" width="28" height="28"/><rect x="168" y="112" width="28" height="28"/>
      <rect x="0" y="140" width="28" height="28"/><rect x="28" y="140" width="28" height="28"/><rect x="56" y="140" width="28" height="28"/><rect x="84" y="140" width="28" height="28"/><rect x="112" y="140" width="28" height="28"/><rect x="140" y="140" width="28" height="28"/><rect x="168" y="140" width="28" height="28"/>
    </g>
    <rect x="28" y="28" width="84" height="84" fill="#2b6cb0" fill-opacity="0.18" stroke="#2b6cb0" stroke-width="2"/>
    <rect x="56" y="56" width="28" height="28" fill="#2b6cb0"/>
    <rect x="112" y="84" width="84" height="84" fill="#d9822b" fill-opacity="0.15" stroke="#d9822b" stroke-width="2" stroke-dasharray="5 3"/>
    <rect x="140" y="112" width="28" height="28" fill="#d9822b"/>
  </g>
  <text x="190" y="228" text-anchor="middle" class="sm">Each output sees only a 3×3 neighborhood; one shared kernel</text>
  <text x="190" y="244" text-anchor="middle" class="sm">Distant information must pass through stacked layers</text>
  <text x="570" y="22" text-anchor="middle">Self-attention (ViT)</text>
  <g transform="translate(470,40)">
    <g stroke="#d0d5dd" fill="#f8fafc">
      <rect x="0" y="0" width="48" height="40"/><rect x="50" y="0" width="48" height="40"/><rect x="100" y="0" width="48" height="40"/><rect x="150" y="0" width="48" height="40"/>
      <rect x="0" y="42" width="48" height="40"/><rect x="50" y="42" width="48" height="40"/><rect x="100" y="42" width="48" height="40"/><rect x="150" y="42" width="48" height="40"/>
      <rect x="0" y="84" width="48" height="40"/><rect x="50" y="84" width="48" height="40"/><rect x="100" y="84" width="48" height="40"/><rect x="150" y="84" width="48" height="40"/>
      <rect x="0" y="126" width="48" height="40"/><rect x="50" y="126" width="48" height="40"/><rect x="100" y="126" width="48" height="40"/><rect x="150" y="126" width="48" height="40"/>
    </g>
    <rect x="50" y="42" width="48" height="40" fill="#2b6cb0"/>
    <g stroke="#2b6cb0" stroke-width="1.3" opacity="0.75">
      <line x1="74" y1="62" x2="24" y2="20"/><line x1="74" y1="62" x2="174" y2="20"/><line x1="74" y1="62" x2="124" y2="62"/><line x1="74" y1="62" x2="174" y2="104"/><line x1="74" y1="62" x2="24" y2="146"/><line x1="74" y1="62" x2="174" y2="146"/><line x1="74" y1="62" x2="124" y2="146"/><line x1="74" y1="62" x2="24" y2="104"/>
    </g>
  </g>
  <text x="570" y="228" text-anchor="middle" class="sm">Every patch token attends to all tokens from the first layer</text>
  <text x="570" y="244" text-anchor="middle" class="sm">Which patches relate, and whether neighbors are similar, is all learned</text>
</svg>
<figcaption>Convolution builds "locality" and "translation equivariance" into the structure; ViT has no such priors and must learn them from data.</figcaption>
</figure>

This leads to the most important experimental conclusion of the ViT paper [[1]](#ref-1):

- **Pretraining only on ImageNet-1k (1.28 million images)**: ViT is worse than a ResNet of similar size (BiT), and the larger ViT-L is even worse than ViT-B, showing that a large model overfits when data is insufficient (see [the neural network basics post, Section 8.1](/deep-learning/en/nn-basics/#81-underfitting-overfitting-and-generalization)).
- **Pretraining on ImageNet-21k (14 million images)**: the two are comparable.
- **Pretraining on JFT-300M (300 million images)**: ViT beats ResNet. ViT-H/14 reaches 88.55% top-1 on ImageNet, higher than the best BiT-L at the time (87.54%), while using about a quarter of the pretraining compute (2.5k versus 9.9k TPUv3 core-days).

The paper's conclusion: **with little data, the inductive biases of convolution are very useful; with enough data, learning these regularities from data is sufficient, and what is learned is more flexible.** [Section 5.1](#51-vit-versus-cnn-the-effect-of-data-size) runs a small experiment on FashionMNIST with 1k, 6k and 60k images to see how the two architectures differ at this "little data" scale.

#### 1.1.4 Making ViT work on small data

ViT's conclusion was for a while read as "ViT must be pretrained on 300 million images." Later work showed that the problem lies mainly in the training recipe:

- **DeiT** [[4]](#ref-4): using only ImageNet-1k, with strong data augmentation (RandAugment, Mixup, CutMix, random erasing), stronger regularization (stochastic depth: randomly skip an entire residual branch during training; see [the neural network basics post, Section 8.2](/deep-learning/en/nn-basics/#82-regularization-l2-and-l1)) and longer training, ViT-B reaches 81.8%; adding distillation from a CNN teacher brings it to 83.4%, on par with CNNs of the same size.
- **Hierarchical ViTs**: Swin Transformer and others bring back local-window attention and stage-by-stage downsampling, which reintroduces some of convolution's priors and suits tasks that need multi-scale features, such as detection and segmentation.
- **Self-supervised pretraining**: MAE (mask 75% of the patches and have the model reconstruct them) and DINO / DINOv2 let a ViT learn good features from large amounts of unlabeled images.

Conversely, once ConvNeXt (2022) "modernized" a CNN with ViT's training recipe and some structural details, it tied with Swin at ImageNet scale. So at the ImageNet scale, a large part of the gap between the two architectures comes from the training recipe; ViT's clear advantages show up at larger scale and in multimodal settings.

#### 1.1.5 When to use ViT

| Scenario | Better choice | Why |
|---|---|---|
| Little data (tens of thousands of images or fewer), little compute, training from scratch | CNN | The convolutional prior is "free" knowledge and training converges fast |
| Large-scale pretraining (tens of millions to billions of images) | ViT | The prior is no longer an advantage, and the Transformer scales more reliably |
| Multimodal (image-text, video, adding images to a language model) | ViT | The output is a token sequence that can be concatenated directly with text tokens |
| Dense prediction such as detection and segmentation | Hierarchical ViT or CNN | Needs multi-scale features; a plain ViT has a single resolution |
| On-device and real-time inference (phones and the like) | CNN or small ViT | Convolution is well optimized on edge hardware, while attention cost grows quadratically with the number of tokens |
| Diffusion backbone (large scale) | DiT (a ViT structure) | See the Background section of [the DiT post](/deep-learning/en/dit/) |

Today ViT is the backbone of most vision foundation models: CLIP, DINOv2, the SAM image encoder (an MAE-pretrained ViT-H), the vision part of multimodal LLMs such as LLaVA (see [the LLaVA post, Section 3](/deep-learning/llava/#3-整体结构)), and the DiT family of generative models.

### 1.2 Why CLIP exists

#### 1.2.1 Limits of supervised classification

Before 2021, vision models were mostly pretrained on labeled classification datasets: ImageNet-1k has 1000 classes and 1.28 million images, and JFT-300M has about 18 thousand classes. This approach has three limits:

1. **The classes are fixed.** The model only knows the 1000 classes it was trained on. To recognize a new class (say, "electric scooter"), you must collect new labels and retrain the classification head.
2. **Labels are expensive.** ImageNet took years of crowdsourced labeling. Scaling the data up another 100 times by hand is nearly impossible.
3. **A class label carries little information.** An image gets a single class index, and every other object, color, action, style and piece of text in the image is thrown away. A description such as "a black cat sitting on a red sofa" carries far more information than the label "cat".

#### 1.2.2 Supervising with natural language

The internet has a huge supply of ready-made "image + text" pairs (alt text, titles and captions on web pages). If we could supervise a vision model directly with this text, all three problems above would be solved at once: no manual labeling is needed, so the scale can be huge; text can describe any concept, not just a fixed set of classes; and one sentence carries far more information than a class index.

There was work along these lines before CLIP (VirTex and ICMLM generate captions to train image features, and ConVIRT uses contrastive learning on medical images), but the data sizes were only a few hundred thousand pairs at most. Visual N-Grams (2017) did zero-shot transfer and reached only 11.5% accuracy on ImageNet. CLIP's contribution was to scale up and to find an efficient training objective:

- **Data**: 400 million image-text pairs collected from the internet (called WIT, WebImageText, in the paper), using about 500 thousand query terms to ensure coverage.
- **Training objective: contrastive learning, not caption generation.** The paper compares three objectives [[2]](#ref-2): generating the caption word by word with a Transformer language model, predicting the bag of words of the caption, and contrastive learning (deciding which text goes with which image). At equal compute, zero-shot ImageNet accuracy improves 3 times faster when predicting the bag of words than when generating captions, and contrastive learning is another 4 times faster than predicting the bag of words. The reason: the same image has countless reasonable descriptions, so generating word by word requires the model to guess the exact wording, which is too hard; contrastive learning only asks the model to recognize "which text was paired with this image" within a batch, which is a suitable difficulty and gives a more direct signal.

#### 1.2.3 Zero-shot classification: replacing the classifier with text

After training, CLIP has an image encoder and a text encoder whose outputs live in the same vector space. Classification needs no classification head:

1. Write each class name as a sentence, such as "a photo of a dog." or "a photo of a cat.", and get one vector per class from the text encoder;
2. Get the image vector from the image encoder;
3. Assign the image to the class whose vector is most similar.

The text vectors play the role of "classifier weights", and new classes can be defined with text at any time. CLIP's largest model (ViT-L/14@336px) reaches 76.2% top-1 on ImageNet this way, on par with a ResNet-50 trained entirely on the 1.28 million labeled ImageNet images, without using a single ImageNet training image [[2]](#ref-2). More important is robustness: on distribution-shifted versions of ImageNet (sketches, cartoons, adversarially filtered images, such as ImageNet-R, ImageNet-Sketch and ImageNet-A), zero-shot CLIP's accuracy drops far less than that of models trained with supervision on ImageNet.

#### 1.2.4 Limits of CLIP

The CLIP paper itself lists quite a few limitations [[2]](#ref-2), and understanding them helps in understanding the follow-up work:

- **Poor at fine-grained and abstract tasks**: distinguishing car models and flower species, counting objects, and judging distance all work poorly. Zero-shot accuracy on MNIST handwritten digits is only 88%, worse than logistic regression trained directly on pixels.
- **Weak compositional relations**: later studies found that CLIP's text vectors are often close to a "bag of words": the vectors of "a horse riding a man" and "a man riding a horse" can be very close. This is one reason early text-to-image models often got attribute binding wrong (drawing "a red cube and a blue ball" with the colors swapped).
- **Biased data**: web image-text pairs carry social biases, and the text and image often do not fully correspond.
- **Needs a very large batch and a lot of compute**: the original CLIP used a batch of 32768, and the largest ViT-L/14 trained for 12 days on 256 V100s.

#### 1.2.5 Why CLIP matters for generative models

A large part of CLIP's value is that other models reuse it:

| Use | Which part | Examples |
|---|---|---|
| Text conditioning for text-to-image | Text encoder (per-token outputs) | SD 1.x (ViT-L/14), SD 2.x (OpenCLIP ViT-H/14), SDXL (two CLIPs concatenated), SD3 and FLUX (CLIP + T5) |
| Image prompts | Image encoder | IP-Adapter, the unCLIP decoder of DALL·E 2 |
| Vision part of multimodal LLMs | Image encoder (per-patch outputs) | LLaVA (v1 uses CLIP ViT-L/14, LLaVA-1.5 uses ViT-L/14@336) |
| Evaluation metric | Similarity of the two encoders | CLIP score (measures how well a generated image matches the prompt; see [the evaluation metrics post, Section 8](/deep-learning/en/metrics/#8-conditional-generation-clip-score)) |
| Open-vocabulary detection and segmentation | Both encoders | OWL-ViT, various open-vocabulary segmentation methods |

Its text vectors suit guiding image generation because they were trained together with images: two texts with nearby vectors describe nearby pictures, not just texts that use similar words.

### 1.3 What you should know after reading

After this section you should know why ViT cuts an image into patches and feeds them to a standard Transformer, and why it falls behind CNNs on small data; why CLIP supervises with natural language, how zero-shot classification works, and where CLIP is used in generative models. [Section 2](#2-notation) fixes the notation, [Section 3](#3-vit) derives and implements ViT, [Section 4](#4-clip) covers CLIP, and [Section 5](#5-experiments-fashionmnist) runs experiments on FashionMNIST.

## 2. Notation

| Symbol | Meaning | Code variable | Shape or value (ViT-B/16) |
|---|---|---|---|
| $$B$$ | Batch size (in CLIP, also the number of image-text pairs in a batch) | `B` | 32768 during CLIP training |
| $$C, H, W$$ | Channels, height and width of the input image | `in_ch`, `img` | $$3, 224, 224$$ |
| $$p$$ | Patch side length | `patch` | 16 |
| $$N = HW/p^2$$ | Number of patch tokens (excluding [CLS]) | `N`, `self.n` | 196 |
| $$D$$ | Hidden dimension of the Transformer | `dim`, `D` | 768 |
| $$L$$ | Number of blocks | `depth` | 12 |
| $$h$$ | Number of attention heads | `heads` | 12 |
| $$d_h = D/h$$ | Dimension per head | `D // self.h` | 64 |
| $$\mathbf{z}_\ell$$ | Output of block $$\ell$$ | `x` | $$B \times (1+N) \times D$$ |
| $$E$$ | Dimension of CLIP's shared vector space | `embed` | 512 for ViT-B/32, 768 for ViT-L/14 |
| $$\mathbf{u}_i, \mathbf{v}_j$$ | Normalized vectors of image $$i$$ and text $$j$$, $$\lVert\mathbf{u}_i\rVert = \lVert\mathbf{v}_j\rVert = 1$$ | `u`, `v` | $$B \times E$$ |
| $$\tau$$, $$s = 1/\tau$$ | Temperature and its inverse (logit scale) | `logit_scale` is $$\log s$$ | Initially $$\tau = 0.07$$, $$s \le 100$$ |

How this maps to the site-wide notation: this post follows the ViT paper, so $$D$$ is the site-wide Transformer width $$d$$, and $$N$$ (or $$1+N$$ with [CLS]) is the sequence length $$T$$; $$h$$, $$d_h = D/h$$ and $$B$$ are the same as elsewhere on the site, and the attention scaling denominator is $$\sqrt{d_h}$$. The [DiT](/deep-learning/en/dit/) post uses the same $$p$$, $$N$$, $$D$$ and $$L$$ as this post. The ViT paper writes the patch side length as $$P$$, which differs from this post only in case.

## 3. ViT

### 3.1 Overall structure

<figure class="ddpm-fig">
<svg viewBox="0 0 760 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="ViT structure: cut patches, linear projection, add CLS and position embeddings, L Transformer blocks, classify from the CLS output">
  <defs><marker id="ah2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <g transform="translate(14,92)">
    <rect x="0" y="0" width="96" height="96" fill="#e6eef8" stroke="#2b6cb0"/>
    <g stroke="#2b6cb0" stroke-width="1"><line x1="24" y1="0" x2="24" y2="96"/><line x1="48" y1="0" x2="48" y2="96"/><line x1="72" y1="0" x2="72" y2="96"/><line x1="0" y1="24" x2="96" y2="24"/><line x1="0" y1="48" x2="96" y2="48"/><line x1="0" y1="72" x2="96" y2="72"/></g>
  </g>
  <text x="62" y="80" text-anchor="middle" class="sm">Image C×H×W</text>
  <text x="62" y="206" text-anchor="middle" class="sm">N blocks of p×p</text>
  <line x1="116" y1="140" x2="150" y2="140" stroke="#667085" marker-end="url(#ah2)"/>
  <rect x="154" y="112" width="96" height="56" rx="8" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="202" y="135" text-anchor="middle">Linear map</text>
  <text x="202" y="153" text-anchor="middle" class="mono">Conv k=s=p</text>
  <line x1="250" y1="140" x2="280" y2="140" stroke="#667085" marker-end="url(#ah2)"/>
  <g transform="translate(286,60)">
    <rect x="0" y="0" width="22" height="22" fill="#fde7d0" stroke="#d9822b"/>
    <rect x="0" y="26" width="22" height="22" fill="#e6eef8" stroke="#2b6cb0"/>
    <rect x="0" y="52" width="22" height="22" fill="#e6eef8" stroke="#2b6cb0"/>
    <rect x="0" y="78" width="22" height="22" fill="#e6eef8" stroke="#2b6cb0"/>
    <text x="11" y="122" text-anchor="middle" class="sm">⋮</text>
    <rect x="0" y="136" width="22" height="22" fill="#e6eef8" stroke="#2b6cb0"/>
    <text x="34" y="16" class="sm">[CLS]</text>
    <text x="34" y="66" class="sm">patch 1…N</text>
    <text x="-4" y="184" class="sm">+ position emb.</text>
    <text x="-4" y="200" class="mono">(1+N)×D</text>
  </g>
  <line x1="372" y1="140" x2="402" y2="140" stroke="#667085" marker-end="url(#ah2)"/>
  <rect x="406" y="44" width="160" height="196" rx="10" fill="#ffffff" stroke="#98a2b3" stroke-dasharray="5 3"/>
  <text x="486" y="36" text-anchor="middle" class="sm">Repeat L times (Pre-LN)</text>
  <rect x="426" y="60" width="120" height="30" rx="6" fill="#f2f4f7" stroke="#98a2b3"/><text x="486" y="80" text-anchor="middle">LayerNorm</text>
  <rect x="426" y="98" width="120" height="30" rx="6" fill="#e6eef8" stroke="#2b6cb0"/><text x="486" y="118" text-anchor="middle">Multi-head attn</text>
  <text x="486" y="144" text-anchor="middle" class="mono">+ residual</text>
  <rect x="426" y="152" width="120" height="30" rx="6" fill="#f2f4f7" stroke="#98a2b3"/><text x="486" y="172" text-anchor="middle">LayerNorm</text>
  <rect x="416" y="190" width="140" height="30" rx="6" fill="#e6eef8" stroke="#2b6cb0"/><text x="486" y="210" text-anchor="middle">MLP (4D, GELU)</text>
  <text x="486" y="234" text-anchor="middle" class="mono">+ residual</text>
  <line x1="566" y1="140" x2="596" y2="140" stroke="#667085" marker-end="url(#ah2)"/>
  <rect x="600" y="112" width="70" height="56" rx="8" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="635" y="135" text-anchor="middle">LN</text>
  <text x="635" y="153" text-anchor="middle" class="sm">take [CLS]</text>
  <line x1="670" y1="140" x2="694" y2="140" stroke="#667085" marker-end="url(#ah2)"/>
  <rect x="698" y="112" width="54" height="56" rx="8" fill="#fde7d0" stroke="#d9822b"/>
  <text x="725" y="135" text-anchor="middle">Linear</text>
  <text x="725" y="153" text-anchor="middle" class="sm">classes</text>
  <text x="380" y="276" text-anchor="middle" class="sm">Apart from the patch-cutting step, the rest is identical to BERT's encoder;</text>
  <text x="380" y="292" text-anchor="middle" class="sm">CLIP's image encoder replaces the last Linear with a projection to the shared space</text>
</svg>
<figcaption>The structure of ViT.</figcaption>
</figure>

In equations, ViT's forward pass is [[1]](#ref-1):

$$
\begin{aligned}
\mathbf{z}_0 &= [\,\mathbf{x}_{\text{cls}};\ \mathbf{x}_p^1 \mathbf{E};\ \mathbf{x}_p^2 \mathbf{E};\ \cdots;\ \mathbf{x}_p^N \mathbf{E}\,] + \mathbf{E}_{\text{pos}}, & \mathbf{E} &\in \mathbb{R}^{(p^2 C) \times D},\ \mathbf{E}_{\text{pos}} \in \mathbb{R}^{(1+N) \times D} \\
\mathbf{z}'_\ell &= \mathrm{MSA}(\mathrm{LN}(\mathbf{z}_{\ell-1})) + \mathbf{z}_{\ell-1}, & \ell &= 1, \dots, L \\
\mathbf{z}_\ell &= \mathrm{MLP}(\mathrm{LN}(\mathbf{z}'_\ell)) + \mathbf{z}'_\ell, & \ell &= 1, \dots, L \\
\mathbf{y} &= \mathrm{LN}(\mathbf{z}_L^0)
\end{aligned}
$$

Here $$\mathbf{x}_p^i \in \mathbb{R}^{p^2 C}$$ is the flattened vector of the $$i$$-th patch, $$\mathbf{z}_L^0$$ is the output at the [CLS] position of the last layer, and the classification head is a linear layer applied to $$\mathbf{y}$$ (during pretraining the paper uses an MLP with one hidden layer, and at fine-tuning time it is replaced by a single linear layer).

### 3.2 Patch embedding

"Flatten a $$p \times p \times C$$ block and multiply by the matrix $$\mathbf{E}$$" and "a convolution with kernel size and stride both equal to $$p$$" are the same operation: the kernel takes one dot product on each non-overlapping block, and the number of output channels is $$D$$. All implementations (including torchvision and OpenAI CLIP) write it as a convolution because it needs no manual reshape.

```python
patch_embed = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
x = patch_embed(img)                 # (B, D, H/p, W/p)
# patches are laid out in row-major order
x = x.flatten(2).transpose(1, 2)     # (B, N, D)
```

> **Pitfall: the patch order.** `flatten(2)` unrolls in row-major order, so token $$i$$ corresponds to the patch in row $$i // (W/p)$$ and column $$i \bmod (W/p)$$. Position embeddings, visualization and interpolation all depend on this order. If you reshape on your own and get the order wrong, the model still trains (the position embeddings just learn a different arrangement), but pretrained weights from others will no longer match when you load them.

The choice of $$p$$ determines the number of tokens: halving $$p$$ makes $$N$$ four times larger, and the attention cost about 16 times larger. ViT-B/16 and ViT-B/32 have almost the same number of parameters (86.6M and 88.2M), but B/16 takes about 17.5 billion multiply-adds per image and B/32 about 4.4 billion, so B/16 costs about 4 times as much, and is also more accurate. This matches the conclusion in DiT that "smaller patches are better, at the price of compute".

### 3.3 The [CLS] token

[CLS] is a learnable $$D$$-dimensional vector prepended to the patch tokens. It does not correspond to any position in the image. After $$L$$ layers of attention, its output summarizes the information of all the patches and is used for classification. The design comes straight from BERT.

An alternative is to average the outputs of all patch tokens (global average pooling, GAP), which is the common choice in CNNs. The appendix of the ViT paper compares the two and finds them comparable, but they need different learning rates [[1]](#ref-1). Many later models (such as MAE fine-tuning, some uses of DINOv2, and SigLIP's attention pooling) use averaging or attention pooling in place of [CLS]. CLIP's ViT image encoder uses [CLS].

### 3.4 Position embeddings

Self-attention is permutation-equivariant with respect to the input order: if you shuffle the tokens, the output is simply shuffled in the same way. Without position embeddings, the model cannot tell which patch is where, and the image becomes a "set of patches".

ViT uses **learnable 1D position embeddings**: a parameter matrix of size $$(1+N) \times D$$, randomly initialized, trained together with the model and added directly to the tokens. The appendix of the paper compares four variants: no position embedding, learnable 1D, learnable 2D (separate row and column embeddings, concatenated) and relative position embeddings. Having no position embedding is clearly worse (about 61.4% versus 64.2% in ImageNet few-shot evaluation), while the three kinds of position embeddings differ very little [[1]](#ref-1). The paper's explanation is that ViT works at the patch level, the $$14 \times 14$$ grid is small, and the model can learn 2D spatial relations even from a 1D embedding. [Section 5.2](#52-what-the-position-embeddings-learn) shows this on a small model: in the learned position embeddings, positions in the same row or column have higher similarity.

> **Compared with DiT:** DiT uses **fixed** 2D sin-cos position embeddings ([the DiT post, Section 4.2](/deep-learning/en/dit/#42-2d-sin-cos-position-encoding)), which are not trained. Generative models often switch between resolutions, and a fixed embedding can be computed directly for the new grid; modern DiTs (FLUX and others) go further and use 2D RoPE (see [the Llama post, Section 5](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)). The ViT and CLIP used for classification use learnable embeddings.

**Interpolating position embeddings when the resolution changes.** Learnable position embeddings are tied to the grid size: a ViT-B/16 trained at 224 has $$14 \times 14$$ positions; when fine-tuning at 384 the grid becomes $$24 \times 24$$, and the original embeddings no longer suffice. ViT treats the $$14 \times 14$$ embeddings as an image with $$D$$ channels and enlarges it to $$24 \times 24$$ with 2D interpolation (the [CLS] embedding is kept separate). Besides patch cutting, this is the only place in ViT that uses 2D structure. CLIP ViT-L/14@336 was also obtained this way, by continuing training from the 224 model.

```python
def interpolate_pos(pos, new_grid):            # pos: (1, 1+g*g, D)
    cls, grid = pos[:, :1], pos[:, 1:]
    g = int(grid.shape[1] ** 0.5)
    grid = grid.reshape(1, g, g, -1).permute(0, 3, 1, 2)          # treat as a D-channel image
    grid = F.interpolate(grid, size=(new_grid, new_grid), mode="bicubic",
                         align_corners=False)
    return torch.cat([cls, grid.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, -1)], 1)
```

### 3.5 The Transformer block

ViT's block uses the **Pre-LN** structure: LayerNorm comes before attention and before the MLP, and the residual connects the input directly to the output. The original Transformer ([the Transformer post, Section 3.6](/deep-learning/en/transformer-study/#36-operations-after-attention-in-the-encoder)) is Post-LN, with LayerNorm after the residual addition. In Pre-LN there is no normalization on the residual path, so gradients flow straight to the shallow layers, deep models train more easily, and a long learning-rate warmup is not needed (see [the neural network basics post, Section 7.2](/deep-learning/en/nn-basics/#72-learning-rate-schedules)). GPT-2, CLIP and DiT all use Pre-LN afterward.

The MLP has two linear layers with an intermediate dimension of $$4D$$ and a GELU activation (see [the neural network basics post, Section 3.3](/deep-learning/en/nn-basics/#33-common-activation-functions)). The attention is standard multi-head scaled dot-product attention:

$$
\mathrm{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_h}}\right)\mathbf{V}, \qquad d_h = D/h
$$

```python
class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        # the Q, K and V projections are merged into one matrix
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):                # x: (B, N, D)
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(x.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    """Pre-LN: x + MSA(LN(x)), then x + MLP(LN(x))"""
    def __init__(self, dim, heads, mlp_ratio=4.0, act=nn.GELU, eps=1e-6):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, eps=eps)
        self.attn = Attention(dim, heads)
        self.ln2 = nn.LayerNorm(dim, eps=eps)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), act(), nn.Linear(hid, dim))

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
        return x + self.mlp(self.ln2(x))
```

ViT does not use the `mask` argument; it is kept for CLIP's text encoder (causal mask) in [Section 4](#4-clip).

| Equation | Code |
|---|---|
| $$\mathbf{Q}, \mathbf{K}, \mathbf{V} = \mathrm{LN}(\mathbf{z})\,[\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V]$$ | `self.qkv(x)`, then reshaped into 3 parts and $$h$$ heads |
| $$\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d_h})\mathbf{V}$$ | `F.scaled_dot_product_attention(q, k, v)` |
| $$\mathbf{z}' = \mathrm{MSA}(\mathrm{LN}(\mathbf{z})) + \mathbf{z}$$ | `x = x + self.attn(self.ln1(x))` |
| $$\mathbf{z}'' = \mathrm{MLP}(\mathrm{LN}(\mathbf{z}')) + \mathbf{z}'$$ | `x + self.mlp(self.ln2(x))` |

> **Pitfall: the LayerNorm eps.** The ViT in torchvision and the original JAX implementation use `eps=1e-6`, while OpenAI CLIP uses PyTorch's default `1e-5`. If eps is wrong when you load pretrained weights, the output shows small deviations that grow gradually through the deep layers. The `Block` in this post takes eps as an argument: 1e-6 for ViT and 1e-5 for CLIP.

### 3.6 The full model and verification

#### A minimal version

First, the shortest code for ViT's input side: cut an image into patches and add [CLS] and position embeddings (shapes are in the hand-worked example at the end of this section).

```python
import torch, torch.nn as nn, torch.nn.functional as F

B, C, H, p, D = 2, 3, 224, 16, 768
x = torch.randn(B, C, H, H)
# equivalent to flattening p*p*C and applying a Linear
patch_embed = nn.Conv2d(C, D, kernel_size=p, stride=p)
tok = patch_embed(x).flatten(2).transpose(1, 2)          # (B, 196, 768)
# a learnable parameter; zeros stand in for it here
cls = torch.zeros(1, 1, D).expand(B, -1, -1)
# learnable position embeddings
pos = torch.randn(1, 1 + tok.shape[1], D) * 0.02
z0 = torch.cat([cls, tok], dim=1) + pos
print(z0.shape)                                          # torch.Size([2, 197, 768])
```

#### Full implementation and verification

```python
class ViT(nn.Module):
    def __init__(self, img=224, patch=16, in_ch=3, dim=768, depth=12, heads=12,
                 mlp_ratio=4.0, n_classes=1000):
        super().__init__()
        self.n = (img // patch) ** 2
        self.patch_embed = nn.Conv2d(in_ch, dim, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, self.n + 1, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_ratio) for _ in range(depth))
        self.ln = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)               # (B, N, D)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x)[:, 0])                                # classify from [CLS]
```

The full code is in [`code/vitclip/vit.py`](https://github.com/chaowang15/deep-learning/tree/main/code/vitclip). To confirm the implementation is correct, `check_vit.py` copies the weights of torchvision's `vit_b_16` (randomly initialized) layer by layer into the model above and compares the outputs on the same random input:

```
max |ours - torchvision| = 0.0
```

The two match exactly. The weight-name correspondence: `conv_proj` → `patch_embed`, `class_token` → `cls`, `encoder.pos_embedding` → `pos`, `encoder.layers.encoder_layer_i.self_attention.in_proj_weight` → `blocks.i.attn.qkv.weight`, `mlp.0 / mlp.3` → `mlp.0 / mlp.2`, `heads.head` → `head`.

#### Working it by hand: tensor shapes of ViT-B/16

**ViT-B/16 processing a 224×224 image:**

| Step | Tensor shape | Notes |
|---|---|---|
| Input | $$B \times 3 \times 224 \times 224$$ | |
| Cut into patches and map linearly | $$B \times 196 \times 768$$ | $$14 \times 14$$ patches, each $$16 \cdot 16 \cdot 3 = 768$$-dimensional, mapped to $$D = 768$$ |
| Add [CLS] and position embeddings | $$B \times 197 \times 768$$ | The position embeddings are also $$197 \times 768$$ learnable parameters |
| 12 Transformer blocks | $$B \times 197 \times 768$$ | Each head's attention matrix is $$197 \times 197$$ |
| Take [CLS], apply the classification head | $$B \times 1000$$ | About 86.6 million parameters, about 17.5 billion multiply-adds per image |

### 3.7 Model configurations

| Model | $$L$$ | $$D$$ | MLP dimension | Heads | Parameters in the paper | This post's implementation (224 input, 1000 classes) |
|---|---|---|---|---|---|---|
| ViT-Ti/16 (DeiT) | 12 | 192 | 768 | 3 | — | 5.7M |
| ViT-S/16 (DeiT) | 12 | 384 | 1536 | 6 | — | 22.1M |
| ViT-B/16 | 12 | 768 | 3072 | 12 | 86M | 86.6M |
| ViT-L/16 | 24 | 1024 | 4096 | 16 | 307M | 304.3M |
| ViT-H/14 | 32 | 1280 | 5120 | 16 | 632M | 632.0M |

Table 1 of the paper gives only Base, Large and Huge [[1]](#ref-1); Tiny and Small come from DeiT [[4]](#ref-4). The parameter counts for B and H match the paper; the paper's value of 307M for L is about 3M higher than this post's implementation, and since the paper does not say how it counts parameters, we cannot tell where the gap comes from. The "/16" in a model name is the patch size, and the same model can be paired with different patch sizes.

## 4. CLIP

### 4.1 Overall structure

<figure class="ddpm-fig">
<svg viewBox="0 0 760 330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="CLIP structure: the image encoder and text encoder each output vectors; after normalization all pairwise dot products give a B×B similarity matrix whose diagonal holds the positive pairs">
  <defs><marker id="ah3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <text x="20" y="46" class="sm">B images</text>
  <g transform="translate(20,56)"><rect x="0" y="0" width="34" height="34" fill="#e6eef8" stroke="#2b6cb0"/><rect x="38" y="0" width="34" height="34" fill="#e6eef8" stroke="#2b6cb0"/><rect x="76" y="0" width="34" height="34" fill="#e6eef8" stroke="#2b6cb0"/></g>
  <line x1="134" y1="73" x2="164" y2="73" stroke="#667085" marker-end="url(#ah3)"/>
  <rect x="168" y="48" width="130" height="50" rx="8" fill="#e6eef8" stroke="#2b6cb0"/>
  <text x="233" y="70" text-anchor="middle">Image encoder</text><text x="233" y="88" text-anchor="middle" class="sm">ViT, take [CLS] → proj.</text>
  <line x1="298" y1="73" x2="328" y2="73" stroke="#667085" marker-end="url(#ah3)"/>
  <text x="334" y="68" class="mono">u = norm(·)</text><text x="334" y="84" class="mono">B×E</text>
  <text x="20" y="196" class="sm">B texts</text>
  <g transform="translate(20,206)"><rect x="0" y="0" width="110" height="20" rx="4" fill="#fde7d0" stroke="#d9822b"/><text x="55" y="14" text-anchor="middle" class="sm">“a dog on grass”</text><rect x="0" y="24" width="110" height="20" rx="4" fill="#fde7d0" stroke="#d9822b"/><text x="55" y="38" text-anchor="middle" class="sm">“a red car”</text></g>
  <line x1="134" y1="226" x2="164" y2="226" stroke="#667085" marker-end="url(#ah3)"/>
  <rect x="168" y="201" width="130" height="50" rx="8" fill="#fde7d0" stroke="#d9822b"/>
  <text x="233" y="223" text-anchor="middle">Text encoder</text><text x="233" y="241" text-anchor="middle" class="sm">causal mask, take [EOT]</text>
  <line x1="298" y1="226" x2="328" y2="226" stroke="#667085" marker-end="url(#ah3)"/>
  <text x="334" y="221" class="mono">v = norm(·)</text><text x="334" y="237" class="mono">B×E</text>
  <g transform="translate(470,60)">
    <text x="90" y="-14" text-anchor="middle" class="sm">logits = s · u vᵀ (B×B)</text>
    <g stroke="#d0d5dd" fill="#f8fafc">
      <rect x="0" y="0" width="44" height="44"/><rect x="46" y="0" width="44" height="44"/><rect x="92" y="0" width="44" height="44"/><rect x="138" y="0" width="44" height="44"/>
      <rect x="0" y="46" width="44" height="44"/><rect x="46" y="46" width="44" height="44"/><rect x="92" y="46" width="44" height="44"/><rect x="138" y="46" width="44" height="44"/>
      <rect x="0" y="92" width="44" height="44"/><rect x="46" y="92" width="44" height="44"/><rect x="92" y="92" width="44" height="44"/><rect x="138" y="92" width="44" height="44"/>
      <rect x="0" y="138" width="44" height="44"/><rect x="46" y="138" width="44" height="44"/><rect x="92" y="138" width="44" height="44"/><rect x="138" y="138" width="44" height="44"/>
    </g>
    <g fill="#2b6cb0"><rect x="0" y="0" width="44" height="44"/><rect x="46" y="46" width="44" height="44"/><rect x="92" y="92" width="44" height="44"/><rect x="138" y="138" width="44" height="44"/></g>
    <g class="mono"><text x="22" y="27" text-anchor="middle" style="fill:#fff">u₁·v₁</text><text x="68" y="27" text-anchor="middle">u₁·v₂</text><text x="68" y="73" text-anchor="middle" style="fill:#fff">u₂·v₂</text><text x="114" y="119" text-anchor="middle" style="fill:#fff">u₃·v₃</text><text x="160" y="165" text-anchor="middle" style="fill:#fff">u₄·v₄</text></g>
    <text x="192" y="26" class="sm">← each row: image i</text><text x="192" y="42" class="sm">picks i among B texts</text>
    <text x="0" y="206" class="sm">↑ each column: text j picks j among B images</text>
    <text x="0" y="224" class="sm">Diagonal = positives; the other B²−B entries are negatives</text>
  </g>
  <line x1="420" y1="78" x2="462" y2="110" stroke="#667085" marker-end="url(#ah3)"/>
  <line x1="420" y1="226" x2="462" y2="190" stroke="#667085" marker-end="url(#ah3)"/>
  <text x="380" y="314" text-anchor="middle" class="sm">s = exp(logit_scale) = 1/τ is a learnable scalar; loss = (row-wise cross-entropy + column-wise cross-entropy) / 2</text>
</svg>
<figcaption>CLIP training: the two encoders map images and texts into the same E-dimensional space, and the similarity of a matching image-text pair (the diagonal) must be higher than that of every non-matching combination in the same batch.</figcaption>
</figure>

CLIP is a **dual-encoder** (two-tower) model: images and text each have an encoder, the two do not interact, and they are compared only at the end through a dot product. This differs from later multimodal LLMs, where image tokens and text tokens interact inside the same Transformer. The benefit of two towers is that the vectors of all images and all texts can be precomputed separately, and retrieval needs only one matrix multiplication.

### 4.2 The image encoder

CLIP trained five ResNet and three ViT versions [[2]](#ref-2), and the ViT versions work best and became widely used. They differ from the ViT of [Section 3](#3-vit) in four small ways (checked against the official code [[3]](#ref-3)):

1. The convolution in patch embedding has **no bias**;
2. After adding the position embeddings and before entering the Transformer, there is an extra LayerNorm (`ln_pre`);
3. The activation is **QuickGELU**: $$x \cdot \sigma(1.702x)$$, an approximation of GELU;
4. At the end, the output at [CLS] goes through `ln_post` and is multiplied by a $$D \times E$$ projection matrix (no bias) that maps it to the shared space, replacing the classification head.

```python
class ImageEncoder(nn.Module):
    def __init__(self, img=224, patch=32, in_ch=3, dim=768, depth=12, heads=12, embed=512):
        super().__init__()
        n = (img // patch) ** 2
        self.patch_embed = nn.Conv2d(in_ch, dim, patch, stride=patch, bias=False)
        self.cls = nn.Parameter(torch.randn(dim) * dim ** -0.5)
        self.pos = nn.Parameter(torch.randn(n + 1, dim) * dim ** -0.5)
        self.ln_pre = nn.LayerNorm(dim)
        # L Blocks, QuickGELU, eps=1e-5
        self.tower = Tower(dim, depth, heads)
        self.ln_post = nn.LayerNorm(dim)
        self.proj = nn.Parameter(torch.randn(dim, embed) * dim ** -0.5)

    def forward(self, x):                                # (B, C, H, W) -> (B, E)
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), 1, -1), x], 1) + self.pos
        x = self.tower(self.ln_pre(x))
        return self.ln_post(x[:, 0]) @ self.proj
```

> **Pitfall: IP-Adapter and LLaVA do not use the same output.** The `forward` above returns the projected global vector ($$E$$-dimensional), which is what CLIP uses for contrastive training. IP-Adapter (the base version) uses this global vector; IP-Adapter Plus and LLaVA **(see [the LLaVA post, Section 4.2](/deep-learning/llava/#42-取哪些特征倒数第二层的全部-patch))** use the outputs of **all patch tokens** from the second-to-last layer ($$N \times D$$, without `ln_post` or the projection), because they need spatial detail.

### 4.3 The text encoder

The text encoder is a Transformer with 12 layers, width 512 (768 for the ViT-L/14 version) and 8 heads, similar in structure to GPT-2 [[2]](#ref-2):

- **Tokenization**: lowercased byte-level BPE (see [the LLM basics post, Section 4.2](/deep-learning/llm-basics/#42-bpe-的训练)) with a vocabulary of 49408 entries (including the start token `[SOT]` and end token `[EOT]`) and a maximum sequence length of 77 tokens. Longer text is truncated. Shorter text is padded with 0 by OpenAI's official `clip.tokenize`, and padded with the `[EOT]` id 49407 by Hugging Face's `CLIPTokenizer` (the one SD 1.x uses; see [the Stable Diffusion post, Section 3.3](/deep-learning/en/stable-diffusion/#33-tokenizer-77-positions)). `[EOT]` is the token with the largest index in the vocabulary (49407).
- **Causal mask**: each token can see only itself and the tokens before it. The paper says it was kept so that a language-modeling objective could be added later; its consequence is that only the last valid token sees the whole sentence.
- **Take the output at the [EOT] position**: after the final LayerNorm (`ln_final`), take the vector at the `[EOT]` position (because of the causal mask, only it has seen the whole sentence) and multiply by the projection matrix to get the $$E$$-dimensional text vector.

```python
class TextEncoder(nn.Module):
    def __init__(self, vocab=49408, ctx=77, dim=512, depth=12, heads=8, embed=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Parameter(torch.randn(ctx, dim) * 0.01)
        self.tower = Tower(dim, depth, heads)
        self.ln_final = nn.LayerNorm(dim)
        self.proj = nn.Parameter(torch.randn(dim, embed) * dim ** -0.5)
        self.register_buffer("mask", torch.ones(ctx, ctx, dtype=torch.bool).tril(),
                             persistent=False)

    def forward(self, ids):                              # (B, L) int -> (B, E)
        L = ids.shape[1]
        x = self.tok(ids) + self.pos[:L]
        x = self.ln_final(self.tower(x, self.mask[:L, :L]))
        eot = ids.argmax(-1)                             # [EOT] has the largest index
        return x[torch.arange(len(x)), eot] @ self.proj
```

> **Pitfall: what `ids.argmax(-1)` relies on to find [EOT].** The official code uses `argmax` to find the position of `[EOT]`, which relies on "`[EOT]` is the token with the largest index in the vocabulary". When padding also uses 49407 (Hugging Face's tokenizer), `argmax` returns the position of the first maximum, which is still the real `[EOT]`. If you swap in your own tokenizer (for example the word-level tokenizer in [Section 5.3](#53-a-mini-clip)), you must put `[EOT]` last in the vocabulary. Otherwise you pick up the output of some other token; the model still trains, but works worse, and the problem is hard to notice.

> **Pitfall: Stable Diffusion uses the per-token outputs, not the $$E$$-dimensional vector here.** SD 1.x takes the outputs at all 77 positions after `ln_final` ($$77 \times 768$$) and feeds them to the U-Net's cross-attention ([the Stable Diffusion post, Section 3.4](/deep-learning/en/stable-diffusion/#34-the-clip-text-encoder-keeping-all-77-vectors)); SD 2.x uses the second-to-last layer's output of OpenCLIP ViT-H. The last line of `forward` above (take `[EOT]`, multiply by the projection) is used only in contrastive training and in SDXL's "pooled" text vector.

### 4.4 The symmetric contrastive loss and the learnable temperature

A batch has $$B$$ image-text pairs. Normalize the outputs of the two encoders into unit vectors $$\mathbf{u}_i, \mathbf{v}_j$$; the similarity matrix is

$$
\ell_{ij} = s \cdot \mathbf{u}_i^\top \mathbf{v}_j, \qquad s = 1/\tau
$$

The loss treats each row and each column as a $$B$$-way classification problem [[2]](#ref-2):

$$
\mathcal{L} = \frac{1}{2}\left[\frac{1}{B}\sum_{i=1}^{B} -\log \frac{e^{\ell_{ii}}}{\sum_{j} e^{\ell_{ij}}} \;+\; \frac{1}{B}\sum_{j=1}^{B} -\log \frac{e^{\ell_{jj}}}{\sum_{i} e^{\ell_{ij}}}\right]
$$

The first term is "image finds text": image $$i$$ must pick out text $$i$$ among the $$B$$ texts; the second term is "text finds image". This kind of loss is called InfoNCE (or the multi-class N-pair loss).

```python
class CLIP(nn.Module):
    def __init__(self, image, text, init_temp=0.07):
        super().__init__()
        self.image, self.text = image, text
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / init_temp)))

    def forward(self, imgs, ids):
        u = F.normalize(self.image(imgs), dim=-1)            # (B, E)
        v = F.normalize(self.text(ids), dim=-1)              # (B, E)
        s = self.logit_scale.exp().clamp(max=100)
        return s * u @ v.t()                                 # (B, B)


def clip_loss(logits):
    y = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y)) / 2
```

| Equation | Code |
|---|---|
| $$\mathbf{u}_i = f_{\text{img}}(x_i) / \lVert f_{\text{img}}(x_i) \rVert$$ | `F.normalize(self.image(imgs), dim=-1)` |
| $$s = 1/\tau = e^{\text{logit\_scale}}$$, capped at 100 | `self.logit_scale.exp().clamp(max=100)` |
| $$\ell_{ij} = s\, \mathbf{u}_i^\top \mathbf{v}_j$$ | `s * u @ v.t()` |
| Row-wise cross-entropy (image finds text) | `F.cross_entropy(logits, y)` |
| Column-wise cross-entropy (text finds image) | `F.cross_entropy(logits.t(), y)` |

**Why the temperature is learned, and why it has a cap.** After normalization, dot products lie only in $$[-1, 1]$$. If $$s = 1$$, the logits differ by at most 2, the softmax is almost uniform, and the loss cannot go down (in the worked example in the Background section the loss is 0.95 instead of 0.08). The larger $$s$$ is, the "sharper" the softmax, and the more the model focuses on the hardest negatives. CLIP makes $$\log s$$ a learnable parameter, with initial $$\tau = 0.07$$ ($$s \approx 14.3$$), and $$s$$ keeps growing during training; to avoid unstable training, $$s$$ is capped at 100 [[2]](#ref-2). By the end of training, $$s$$ reached 100 in the official CLIP models. Parameterizing as $$\log s$$ instead of $$s$$ guarantees that $$s$$ stays positive, and a multiplicative change becomes an additive one in log space, which is easier to optimize.

**Why the batch size matters.** Each image has $$B-1$$ negatives. The more negatives, the harder the task and the finer the learned representation. CLIP used $$B = 32768$$: the similarity matrix has a billion entries, and the vectors from all GPUs must be gathered (all-gather) before computing it. This is one of the main reasons CLIP is expensive to train, and it is the problem SigLIP sets out to solve ([Section 6](#6-further-developments)).

> **Pitfall: "false negatives" within a batch.** The loss assumes that only the diagonal entries in a batch are matching pairs. But if a batch contains two images that both show "a dog", with similar captions, they are also pushed apart as negatives. Web data is large and varied, so this happens rarely; on data with very few classes (for example FashionMNIST in [Section 5.3](#53-a-mini-clip), which has only 10 classes), many samples in a batch belong to the same class, and the loss has a clear lower bound, which [Section 5.3](#53-a-mini-clip) computes.

#### A minimal version

CLIP's loss takes only a few lines. Below, a $$3 \times 3$$ similarity matrix (the same numbers as in the hand-worked example that follows) gives the symmetric contrastive loss:

```python
sim = torch.tensor([[0.30, 0.10, 0.05],
                    [0.12, 0.25, 0.08],
                    [0.02, 0.06, 0.28]])                 # dot products of normalized vectors
logits = sim / 0.07                                      # multiply by 1/tau
y = torch.arange(3)                                      # image i is paired with text i
loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y)) / 2
print(logits.softmax(1)[0].round(decimals=2), round(loss.item(), 3))
# tensor([0.9200, 0.0500, 0.0300]) 0.119
```

#### Working it by hand: a similarity matrix of three image-text pairs

**CLIP's similarity matrix:** suppose a batch has $$B = 3$$ image-text pairs. The dot products (cosine similarities) between every normalized image vector and every normalized text vector are

$$
\begin{bmatrix} 0.30 & 0.10 & 0.05 \\ 0.12 & 0.25 & 0.08 \\ 0.02 & 0.06 & 0.28 \end{bmatrix}
$$

Row $$i$$, column $$j$$ is the similarity between image $$i$$ and text $$j$$; the diagonal holds the matching pairs. Cosine similarity lies only in $$[-1, 1]$$ and the differences are small, so a softmax applied directly gives an almost uniform distribution. CLIP multiplies it by $$1/\tau$$ (initially $$\tau = 0.07$$, i.e. a factor of about 14.3) before the softmax. The first row becomes $$[4.29, 1.43, 0.71]$$, the diagonal probability after softmax is 0.92, and the cross-entropy loss of this row is $$-\log 0.92 = 0.08$$. Without the factor $$1/\tau$$, the probability would be only 0.39 and the loss 0.95. The temperature determines how sensitive the loss is to differences in similarity, and [Section 4.4](#44-the-symmetric-contrastive-loss-and-the-learnable-temperature) discusses it in detail.

### 4.5 Verifying the parameter counts

| Model | Image encoder | Text encoder | $$E$$ | This post's implementation: total / image / text |
|---|---|---|---|---|
| ViT-B/32 | $$L=12, D=768, p=32$$ | $$L=12, D=512$$, 8 heads | 512 | 151.3M / 87.8M / 63.4M |
| ViT-B/16 | $$L=12, D=768, p=16$$ | Same | 512 | 149.6M / 86.2M / 63.4M |
| ViT-L/14 | $$L=24, D=1024, p=14$$ | $$L=12, D=768$$, 12 heads | 768 | 427.6M / 304.0M / 123.7M |
| ViT-L/14@336 | Same, 336 input | Same | 768 | 427.9M / 304.3M / 123.7M |

These match the parameter counts of the models released by the official `openai/CLIP` (about 151.3M for ViT-B/32 and about 427.6M for ViT-L/14). The text encoder of ViT-L/14 has about 120 million parameters; it is the text encoder that SD 1.x uses frozen. One more check: at random initialization all the logits are almost equal, so the loss should be about $$\log B$$; with $$B = 256$$ the measured value is 5.545, and $$\log 256 = 5.545$$.

### 4.6 Zero-shot classification and prompt engineering

Zero-shot classification turns the class names into text vectors and uses them as the weights of a classifier:

```python
@torch.no_grad()
def zero_shot_classifier(model, classnames, templates):
    W = []
    for c in classnames:
        texts = [t.format(c) for t in templates]           # e.g. "a photo of a {}."
        v = F.normalize(model.text(tokenize(texts)), dim=-1)
        # average over several prompts (prompt ensembling)
        W.append(F.normalize(v.mean(0), dim=-1))
    return torch.stack(W)                                  # (num_classes, E)

# prediction: logits = F.normalize(model.image(x), dim=-1) @ W.t(), then argmax
```

The CLIP paper found that how the prompt is written matters a lot [[2]](#ref-2):

- **Using only the class name works poorly**, because the text seen in training is rarely a single word, and words have multiple meanings ("crane" can be a bird or a machine). With a template such as "A photo of a {label}.", ImageNet accuracy improves by 1.3%.
- **Adding context for the dataset**: for example, for a pet dataset, use "A photo of a {label}, a type of pet."
- **Prompt ensembling**: use several templates for the same class (ImageNet used 80, such as "a bad photo of a {}." and "a sculpture of a {}."), average the text vectors and normalize again. On ImageNet this improves accuracy by another 3.5% over a single default prompt. Prompt engineering and ensembling together improve accuracy by nearly 5%.

The ensemble is done in the vector space (averaging the text vectors) rather than on the probabilities, so the inference cost is the same as with a single prompt: each class has just one vector.

**Zero-shot versus linear probe.** Another way to evaluate is to freeze the image encoder and train a linear classifier on its outputs with labeled data (a linear probe). The CLIP paper found that zero-shot CLIP performs roughly like a linear probe trained with 4 examples per class; with enough labeled data, the linear probe is better. The mini CLIP in [Section 5.3](#53-a-mini-clip) reports both numbers.

## 5. Experiments: FashionMNIST

Three small experiments, all run on a 4-core CPU, with code in [`code/vitclip/`](https://github.com/chaowang15/deep-learning/tree/main/code/vitclip).

### 5.1 ViT versus CNN: the effect of data size

Under the same training setup, compare the test accuracy of a small CNN and a small ViT at different training set sizes (`exp_data_size.py`):

- **CNN**: two $$3 \times 3$$ convolution layers (32 and 64 channels, each followed by 2x pooling) plus two fully connected layers, 420 thousand parameters, about 4 million multiply-adds per image.
- **ViT**: $$p = 4$$ ($$7 \times 7 = 49$$ patch tokens plus [CLS]), $$D = 64$$, $$L = 6$$, 4 heads, 310 thousand parameters, about 15 million multiply-adds per image.
- **Training**: randomly sample 1k, 6k and 60k images from the 60 thousand training images; both models train for 2000 steps with batch size 128 and AdamW (learning rate $$10^{-3}$$, weight decay 0.05, cosine decay after 100 warmup steps; see [the neural network basics post, Section 7.1](/deep-learning/en/nn-basics/#71-from-sgd-to-adamw)), with random shifts of 2 pixels and horizontal flips as data augmentation. Evaluation uses the full 10 thousand test images.

![Data size versus accuracy](/deep-learning/assets/vit-clip/data_size-en.png)

| Training images | CNN train / test accuracy | ViT train / test accuracy | Gap (test) |
|---|---|---|---|
| 1k | 99.2% / 83.9% | 90.7% / 79.1% | 4.8 |
| 6k | 92.2% / 87.9% | 84.2% / 82.7% | 5.2 |
| 60k | 89.8% / 89.1% | 83.6% / 83.5% | 5.5 |

(Training accuracy is measured on the first 5000 images of the training subset, without data augmentation.)

**Result: the CNN is better at every data size, and the gap does not shrink as data grows (about 5 percentage points).** This experiment does not reproduce the trend in the ViT paper where "with more data, ViT catches up with and overtakes the CNN", and the reasons are clear:

- **60k images are still several orders of magnitude away from the range where ViT wins.** In the ViT paper the two are on par at ImageNet-21k (14 million images), and ViT overtakes ResNet at JFT-300M (300 million images). Everything from 1k to 60k falls in the "little data" range, where the convolutional prior stays useful.
- **ViT not only generalizes worse, it is also not fully trained.** With 1k images, the CNN's training accuracy has already reached 99.2% (it has nearly memorized the training set) while the test accuracy is still 83.9%; ViT's training accuracy is only 90.7%. With 6k and 60k, ViT's training accuracy (84%) is also clearly below the CNN's (90%–92%). In other words, with the same 2000 steps, ViT fits even the training set more slowly: without the locality prior it must first learn from data that "adjacent pixels are correlated", which itself costs training. This matches what we see in [the DiT post, Section 8.1](/deep-learning/en/dit/#81-dit-vs-u-net): Transformers start slowly and need more training.
- **ViT is more expensive per step.** On the CPU, one ViT run takes about 250 seconds and the CNN about 50 seconds.

So what this experiment shows is that "with little data and short training, the CNN's prior is a real advantage", not the main conclusion of the ViT paper. Seeing ViT catch up with the CNN is not possible at CPU scale; the paper's conclusion needs tens of millions of pretraining images or more.

### 5.2 What the position embeddings learn

Take the ViT trained on 60k images in [Section 5.1](#51-vit-versus-cnn-the-effect-of-data-size) and compute the pairwise cosine similarities between the 49 patch position embeddings. The small panel at row $$r$$ and column $$c$$ in the figure below shows the similarity between the embedding at position $$(r, c)$$ and all 49 positions (brighter means more similar):

![Position embedding similarity](/deep-learning/assets/vit-clip/pos_embed_sim.png)

The position embeddings are randomly initialized and added as a 1D sequence, so the model does not know that "token 8 is directly below token 1". But after training, grouping the similarities by 2D position and averaging gives:

| Relation between the two positions | Mean cosine similarity |
|---|---|
| Vertically or horizontally adjacent | 0.51 |
| Same row, mirrored left-right (column $$c$$ and column $$6-c$$) | 0.59 |
| Same row (other) | 0.21 |
| Same column (other) | 0.25 |
| Different row and different column | −0.08 |

- **It learned the 2D structure.** Adjacent positions have the most similar embeddings, then positions in the same row or column, and the remaining positions are close to orthogonal. This agrees with the visualization in the appendix of the ViT paper [[1]](#ref-1): the 1D learnable embedding finds the row and column structure on its own, which is why 1D and 2D embeddings perform about equally.
- **It learned left-right symmetry.** The similarity of mirrored positions is even higher than that of adjacent ones. This comes from the **horizontal flip** augmentation used in training: after a flip, the content of column $$c$$ appears in column $$6-c$$, the two positions are interchangeable for classification, and the model makes their embeddings similar. The position embeddings learn not just geometric position but also the symmetries in the data (and the augmentation).

### 5.3 A mini CLIP

The real CLIP needs hundreds of millions of image-text pairs. Here we use FashionMNIST with **synthetic captions** to build a version that trains in a few minutes on a CPU (`exp_clip.py`), with the goal of actually running every component of [Section 4](#4-clip).

**Data.** Each time a training image is sampled, a caption is generated at random:

- Pick one of 6 templates at random: "a photo of a {}", "a picture of a {}", "an image of a {}", "a {}", "this is a {}", "a product photo of a {}";
- Pick the class name at random from its synonyms, such as trousers / pants / jeans, sneaker / trainer / running shoe;
- For half of the captions, put an adjective, "dark" or "light", in front: if the mean pixel brightness of the garment is below the median of its class, it is dark, otherwise light. This puts information beyond the class into the caption.

For example, for the same image of trousers, the caption this time is "a picture of a dark jeans" and next time it might be "this is a pants". **Training does not use the class labels**, only the image-text pairing.

**Model.** The image tower is the `ImageEncoder` from [Section 4.2](#42-the-image-encoder) ($$p = 4$$, $$D = 64$$, $$L = 4$$, 4 heads); the text tower is the `TextEncoder` from [Section 4.3](#43-the-text-encoder) (word-level tokenizer, 44 words, at most 12 tokens, $$D = 64$$, $$L = 2$$, with causal mask, `[EOT]` placed last in the vocabulary); the shared space has $$E = 64$$, for 320 thousand parameters in total. Batch size 256, 1500 training steps, AdamW (learning rate $$10^{-3}$$, cosine decay), initial $$\tau = 0.07$$. It takes about 4 minutes on a 4-core CPU.

**Training curves and temperature:**

![Training loss and temperature](/deep-learning/assets/vit-clip/clip_curves-en.png)

**Zero-shot classification** (10 thousand test images, no classifier trained with any labels):

| Method | Test accuracy |
|---|---|
| A single prompt "a photo of a {class name}" | 88.7% |
| Prompt ensembling (6 templates × all synonyms of each class, averaged text vectors) | 88.6% |
| A template not seen in training, "a photo of the {class name}" | 88.5% |
| Linear probe (frozen image tower, linear classifier trained on 10 thousand labeled training images) | 88.7% |

One test image per class, with the softmax probabilities over the 10 class prompts:

![Probability matrix of zero-shot classification](/deep-learning/assets/vit-clip/clip_zeroshot_matrix.png)

**Text-to-image retrieval** (rank the 10 thousand test images by similarity, taking the top 8 for each row):

![Text-to-image retrieval](/deep-learning/assets/vit-clip/clip_retrieval.png)

Results and analysis:

- **Classification is learned from image-text pairing alone.** Zero-shot accuracy is 88.7%, almost the same as the linear probe trained with labels (88.7%), and close to the supervised CNN in [Section 5.1](#51-vit-versus-cnn-the-effect-of-data-size) (60k images, 89.1%). In the CLIP paper, zero-shot performance is about that of a linear probe with 4 examples per class; here the two are tied because in this task the captions carry exactly the same class information as the labels, while real web image-text pairs are far noisier. The confusion is mainly among shirt, t-shirt, pullover and coat (only 63% of shirts are classified correctly, and 14% are classified as t-shirt), with a little confusion among the three kinds of shoes, consistent with the usual errors of supervised classifiers on FashionMNIST.
- **It learned attributes beyond the class.** Within each class, choosing between "a photo of a dark X" and "a photo of a light X" to decide whether the image belongs to the darker or lighter half gives an average accuracy of 94.4% (sandals and sneakers are lowest, at about 88%–90%, because they have few pixels and a less stable brightness estimate). In the retrieval results, "dark bag" and "light bag" return clearly different images. This is the benefit of supervising with text rather than class labels: whatever the caption contains, the model learns.
- **Prompt ensembling brings no improvement here.** The training templates and synonyms are few, so the class vector from each prompt is already almost the same, and averaging adds no new information. Prompt ensembling works in the real CLIP because the training text is written in endlessly varied ways, a single prompt's vector carries an accidental bias, and averaging cancels it out. The unseen template "a photo of the ..." gives almost the same accuracy, which shows that the text tower does not memorize whole sentences and relies mainly on the class word.
- **The loss stalls at about 3.2, far above 0.** This is the "false negatives" problem described in [Section 4.4](#44-the-symmetric-contrastive-loss-and-the-learnable-temperature): with 10 classes and batch size 256, each image has on average $$k = 26.5$$ images of the same class in the batch (including itself). Captions of images in the same class differ only in the template, synonym and brightness word, and the template and synonym carry no information about the image, so the model cannot possibly tell "which of these 26 images of trousers does the caption 'a picture of a pants' belong to". Assuming the model perfectly distinguishes the class and the brightness and nothing else, we can estimate the loss lower bound: for image-to-text, about $$0.75k$$ captions fit equally well (the half of captions without adjectives, plus a quarter with the right adjective); for text-to-image, a caption without an adjective matches $$k$$ images and one with an adjective matches $$k/2$$. The lower bound is about $$\tfrac{1}{2}\log(0.75k) + \tfrac{1}{4}[\log k + \log(k/2)] \approx 2.96$$. The actual 3.2 is not far from this bound.
- **The temperature barely changes** ($$1/\tau$$ goes from 14.3 to 14.9), whereas in the real CLIP $$1/\tau$$ rises all the way to 100. The reason is the same: when samples of the same class cannot be told apart, sharpening the softmax further cannot reduce the loss, and only makes the errors among same-class samples more "confident", so the temperature stays in the middle. In real data almost every caption is unique, the correct pairing can be separated from all negatives, and raising $$1/\tau$$ keeps reducing the loss. The contrast shows that how large the temperature gets depends on how well positives and negatives in the data can be told apart.

> **Pitfall: do not apply weight decay to logit_scale.** As in OpenCLIP, in this experiment `logit_scale`, biases and LayerNorm parameters get no weight decay. If weight decay of 0.05 is applied to all parameters, `logit_scale` is pulled toward 0 ($$1/\tau$$ is pulled toward 1); in this experiment the final $$1/\tau$$ is 14.0 (14.9 without decay), and the zero-shot accuracy barely changes (88.6% versus 88.7%). In real-scale training, the temperature has to rise all the way to 100, so the effect of decaying it would be much larger.

### 5.4 What these experiments do and do not show

| Experiment | What it shows | What it does not show |
|---|---|---|
| ViT versus CNN across data sizes | With little data and short training, the convolutional prior is a real advantage; ViT fits even the training set more slowly | That ViT beats CNN on large data. That needs tens of millions to hundreds of millions of images, which is out of reach at CPU scale |
| Position embedding visualization | A 1D learnable embedding can learn 2D structure on its own, and also the symmetry introduced by data augmentation | Which is better, 1D or 2D embeddings (that needs an ablation on larger data) |
| Mini CLIP | The symmetric contrastive loss, two towers, taking features at [EOT] and prompt-based classification all work; text supervision can learn attributes beyond the class; same-class samples in a batch create a loss lower bound and leave the temperature in the middle | The zero-shot ability and robustness of the real CLIP. That comes from 400 million diverse image-text pairs, while the captions here are synthesized from 10 classes, and the "zero-shot" class names appeared in the training captions |

The last point deserves emphasis: "zero-shot" here means **no classifier was trained and no labels were used**, not "the class was never seen". The same holds for the real CLIP's zero-shot: most ImageNet class names appear in web text, and CLIP's ability comes from the training data covering enough concepts.

## 6. Further developments

| Model | Year | Main change relative to CLIP |
|---|---|---|
| ALIGN | 2021 | 1.8 billion noisier, almost unfiltered image-text pairs; EfficientNet + BERT. Shows that data scale can make up for noise |
| OpenCLIP [[5]](#ref-5) | 2022–2023 | Reproduces and scales up CLIP on the public LAION-400M / LAION-2B. ViT-H/14 reaches 78.0% zero-shot on ImageNet and ViT-bigG/14 80.1%; finds that zero-shot performance improves as a power law in model size, data and compute |
| CoCa | 2022 | Adds a caption-generating decoder on top of the contrastive loss, training both objectives together |
| EVA-CLIP | 2023 | Initializes the image encoder from a ViT pretrained with MIM, and adds training tricks, greatly reducing training cost |
| SigLIP [[6]](#ref-6) | 2023 | Replaces the softmax loss with a pairwise sigmoid loss; see below |
| MetaCLIP, DFN | 2023 | Mainly improve the data: balance the class distribution by metadata, and filter for high-quality image-text pairs with a filtering network |

**SigLIP's sigmoid loss.** The softmax contrastive loss normalizes over whole rows and columns, so the entire batch's similarity matrix must be computed first. SigLIP treats each pair $$(i, j)$$ as an independent binary classification problem: "is this image-text pair a match?" [[6]](#ref-6):

$$
\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B} \log \sigma\big(z_{ij}\,(s\, \mathbf{u}_i^\top \mathbf{v}_j + b)\big), \qquad z_{ij} = \begin{cases} 1 & i = j \\ -1 & i \ne j \end{cases}
$$

$$b$$ is a learnable bias initialized to $$-10$$, because negatives far outnumber positives, so at the start the model should lean toward "not a match". Each term involves only one pair, so the computation can be split into blocks across devices without all-gathering the whole matrix; at small batch sizes it works clearly better than the softmax loss, and beyond a batch of about 32 thousand the two differ little. SigLIP's image encoder was later used by multimodal models such as PaliGemma.

**How CLIP is used in generative models in detail** (supplementing the table in [Section 1.2](#12-why-clip-exists)):

- **SD 1.x**: the text encoder of OpenAI CLIP ViT-L/14, taking the per-token output of the last layer, $$77 \times 768$$.
- **SD 2.x**: switches to the text encoder of OpenCLIP ViT-H/14, taking the second-to-last layer's output ($$77 \times 1024$$).
- **SDXL**: the second-to-last layer outputs of two text encoders, CLIP ViT-L and OpenCLIP ViT-bigG, are concatenated along the channel dimension ($$768 + 1280 = 2048$$), and bigG's pooled vector is additionally added to the time embedding.
- **SD3, FLUX**: CLIP's pooled vector serves as a global condition (through adaLN, like the class embedding in [DiT](/deep-learning/en/dit/)), while the per-token text mainly comes from a pure language model such as T5-XXL, because CLIP's text encoder is weaker on long prompts and complex compositional relations.
- **DALL·E 2 (unCLIP)**: a prior model first generates a CLIP image vector from the CLIP text vector, and a diffusion decoder then generates the image from the image vector.
- **IP-Adapter**: the CLIP image vector is projected into a few tokens, and an extra cross-attention branch is added ([IP-Adapter](/deep-learning/ip-adapter/)).
- **LLaVA**: LLaVA-1.5 takes the 576 patch tokens from the second-to-last layer of CLIP ViT-L/14@336 (LLaVA v1 uses ViT-L/14 with 224 input, 256 tokens) and, after an MLP projection, feeds them to the language model as input tokens; see [the LLaVA post](/deep-learning/llava/) for details.

## 7. Summary

| | ViT | CLIP |
|---|---|---|
| Problem addressed | Can vision use a standard Transformer like NLP does, and improve with scale | Get rid of fixed classes and manual labels, and supervise vision directly with web image-text pairs |
| Input | Images | Image-text pairs |
| Structure | Patch embedding + [CLS] + learnable position embeddings + $$L$$ Pre-LN blocks | Image tower (ViT) + text tower (causal Transformer), each projected to $$E$$ dimensions |
| Training objective | Supervised classification (cross-entropy) | Symmetric InfoNCE, learnable temperature $$\tau$$, $$1/\tau \le 100$$ |
| Key hyperparameters | $$p$$ (determines token count and compute), $$L$$, $$D$$ | Batch size (number of negatives), temperature, data scale |
| Conclusion | Worse than CNN with little data, better than CNN with a lot of data | 76.2% zero-shot on ImageNet, more robust under distribution shift |
| Main limitations | Needs big data or strong augmentation; a single resolution | Weak at fine-grained tasks, counting and compositional relations; high batch and compute requirements |
| In generative models | The backbone structure of DiT | SD's text encoder, IP-Adapter's image encoder, CLIP score |

## 8. Self-check

1. ViT-B/16 and ViT-B/32 have almost the same number of parameters. Why is the compute of B/16 much larger?
2. Can ViT still work without position embeddings?
3. A ViT trained at 224 is to be fine-tuned at 384. What happens to the position embeddings?
4. Why is ViT worse than ResNet on ImageNet-1k but better on JFT-300M?
5. Why is CLIP's loss "symmetric"? Would one direction be enough?
6. What happens if the temperature $$\tau$$ is too large or too small? Why cap $$1/\tau \le 100$$?
7. Why does CLIP's text encoder take the output at the [EOT] position?
8. Which output of the CLIP text encoder does Stable Diffusion use? How does it differ from the one used in contrastive training?
9. In zero-shot classification, where is the prompt ensemble averaged? What does it cost?
10. What is the main benefit of SigLIP's sigmoid loss over the softmax loss? Why is the bias $$b$$ initialized to $$-10$$?

<details markdown="1">
<summary>Answers</summary>

1. The parameters are mostly in the Transformer blocks and do not depend on the number of tokens; going from patch 32 to 16 raises the token count from 49 to 196, so the compute of each linear layer becomes 4 times larger and that of the attention matrix about 16 times larger, for about 4 times the total compute (17.5 billion versus 4.4 billion multiply-adds). Only the parameters of the patch embedding and position embeddings change with $$p$$.
2. It trains, but the image becomes a "set of patches" and the model does not know which patch is where. In the paper's ablation the accuracy drops clearly, while the 1D, 2D and relative position embeddings differ very little.
3. Treat the $$14 \times 14$$ patch position embeddings as an image with $$D$$ channels and interpolate it bicubically to $$24 \times 24$$; the [CLS] embedding stays unchanged.
4. A CNN's locality and translation equivariance are priors built into its structure, which are very useful with little data; ViT must learn these regularities from data and needs more of it. With enough data, the benefit of the prior disappears, and the patterns the Transformer learns are more flexible. DeiT shows that strong augmentation and distillation can partly make up for the data size.
5. The row direction makes each image find its matching text among $$B$$ texts (zero-shot classification uses this direction), and the column direction makes each text find its matching image among $$B$$ images (text-to-image search uses this direction). Training with only one direction also works, but retrieval in the other direction is not directly optimized; averaging the two directions trains both uses.
6. If $$\tau$$ is too large ($$1/\tau$$ small), the differences in cosine similarity are compressed, the softmax is close to uniform, and the loss cannot go down; if $$\tau$$ is too small, the softmax looks only at the hardest negatives, the gradients are sharp, and training is unstable. CLIP makes it learnable and caps $$1/\tau$$ at 100 to prevent instability.
7. The text encoder has a causal mask, so only the last valid token has seen the whole sentence. The official code finds it with `ids.argmax(-1)`, which requires the index of [EOT] to be the largest in the vocabulary (when padding also uses 49407, `argmax` returns the first maximum, which is still [EOT]).
8. SD 1.x uses the per-token outputs at all 77 positions after `ln_final` ($$77 \times 768$$) for cross-attention; contrastive training uses only the one vector at the [EOT] position, multiplied by the projection matrix. SDXL, SD3 and FLUX additionally use this pooled vector as a global condition.
9. The text vectors of the multiple prompts of the same class are averaged and then normalized, so each class still has just one vector. The inference cost is exactly the same as with a single prompt; it only costs a few extra text-encoder passes in advance.
10. The loss of each image-text pair is independent, with no row-wise or column-wise normalization, so it can be computed in blocks without all-gathering the whole $$B \times B$$ matrix, and it works better at small batch sizes. Each image has 1 positive and $$B-1$$ negatives, and $$b = -10$$ makes the model predict "not a match" at the start, so that the loss is not dominated by the many negatives early on.

</details>

## 9. Key takeaways

- **ViT cuts an image into $$p \times p$$ patches and treats them as tokens**, adds [CLS] and learnable position embeddings, and classifies with a standard Pre-LN Transformer encoder; patch embedding is just a convolution with kernel size and stride $$p$$.
- **ViT has almost no inductive bias for images**: worse than CNN with little data, better than CNN with a lot of data (JFT-300M); DeiT trained it well on ImageNet-1k too, with strong augmentation and distillation. On FashionMNIST from 1k to 60k images, the CNN is about 5 percentage points above a ViT of similar size, and ViT fits even the training set more slowly.
- **The position embeddings are 1D and learnable**, yet the structure they learn is 2D; when the resolution changes, interpolate them in 2D.
- **CLIP is a two-tower model**: the ViT image encoder takes [CLS], the causal Transformer text encoder takes [EOT], each is projected and normalized into the same space, and the model is trained with symmetric InfoNCE.
- **The temperature is learnable**: $$\log(1/\tau)$$ is a parameter, initial $$\tau = 0.07$$, with $$1/\tau$$ capped at 100; the larger the batch, the more negatives, and CLIP used 32768.
- **Zero-shot classification** uses the text vectors of class prompts as classifier weights; prompt templates and prompt ensembling clearly improve the results. The mini CLIP, using no labels and only synthetic image-text pairs, reaches 88.7% zero-shot accuracy, tied with the linear probe, and also learns attributes such as dark / light.
- **CLIP's limitations**: weak at fine-grained tasks, counting and compositional relations; same-class samples in a batch are treated as negatives.
- **In generative models**: SD uses the per-token outputs of the CLIP text encoder, IP-Adapter uses the image vector, and LLaVA uses the patch tokens of the second-to-last layer; SD3 and FLUX use CLIP and T5 together.
- This post's implementations: the ViT output matches torchvision's `vit_b_16` exactly; the parameter counts of every CLIP configuration match the official models.
- **Pitfalls**: patches are laid out in row-major order, and position embeddings and interpolation both depend on this order; ViT and CLIP use different LayerNorm eps values; finding [EOT] with `argmax` requires it to be the token with the largest index in the vocabulary; SD uses the per-token outputs, not the projected global vector; do not apply weight decay to `logit_scale`.

