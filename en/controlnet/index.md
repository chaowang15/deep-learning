---
date: 2026-11-27 00:05:00 -0800
tags: [Diffusion, ControlNet, Control, Stable Diffusion]
keywords: >-
  ControlNet, spatial conditioning, zero convolution, trainable copy, frozen U-Net, Canny edge, depth, pose, segmentation, control scale, classifier-free guidance, guess mode, Multi-ControlNet, Stable Diffusion 1.5, diffusers, PyTorch.
summary: >-
  How ControlNet adds spatial control (edges, depth, pose) to a pretrained diffusion model without changing it: freeze the U-Net, train a copy of its first half, and add its outputs back through zero-initialized convolutions. We cover the math, a runnable Tiny ControlNet with real FashionMNIST experiments, the exact SD 1.5 ControlNet (361M parameters), CFG and guess mode, and Diffusers.
layout: note
lang: en
title: "ControlNet: adding spatial control to diffusion models"
description: "How ControlNet adds edge, depth and pose control to a frozen diffusion model: trainable copy, zero convolutions, a runnable tiny ControlNet trained on FashionMNIST, the exact SD 1.5 ControlNet, CFG and guess mode, and diffusers usage."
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

# ControlNet: adding spatial control to diffusion models

[Stable Diffusion](/deep-learning/en/stable-diffusion/) uses text to tell the model *what* to draw, but text is a poor way to say *where* things go, what pose they take, or what shape their outline has. ControlNet fills this gap. You give the model a **condition image of the same size as the output** (an edge map, a depth map, a human skeleton, a segmentation map, and so on), and the generated image follows its spatial structure.

The approach comes down to three steps:

1. **Freeze** a trained diffusion U-Net (see [the neural network basics post, Section 12.2](/deep-learning/en/nn-basics/#122-u-net)) and do not change a single parameter;
2. **Copy the first half of this U-Net (the encoder and the middle block)**. The copy is trainable and also receives the condition image;
3. Pass the copy's output at each resolution through a **zero-initialized convolution** and add it back, as a residual, to the frozen U-Net's skip connections and middle block.

Because the convolutions in step 3 start at all zeros, at the beginning of training the whole model is **exactly the same** as the original. Training then starts from this point and gradually learns to "modify the features of each layer according to the condition image". Below we first explain why each of these three choices is made, then train a full example on a small model, and finally give the layer-by-layer exact structure on SD 1.5 and how to use it in practice.

## References

This post mainly follows the original ControlNet paper [[1]](#ref-1) and the official repository [[2]](#ref-2); for Diffusers training and inference we follow [[3]](#ref-3). Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] Main paper**: Zhang, Rao, Agrawala. *Adding Conditional Control to Text-to-Image Diffusion Models*. ICCV 2023. [arxiv.org/abs/2302.05543](https://arxiv.org/abs/2302.05543). The trainable copy, zero convolutions, sudden convergence and guess mode all come from this paper.
- <a id="ref-2"></a>**[2] Official repository**: lllyasviel/ControlNet [github.com/lllyasviel/ControlNet](https://github.com/lllyasviel/ControlNet). Preprocessors for the various condition images, and the ControlNet weights for SD 1.5.
- <a id="ref-3"></a>**[3] Diffusers training docs**: Hugging Face Diffusers: ControlNet training [huggingface.co/docs/diffusers/en/training/controlnet](https://huggingface.co/docs/diffusers/en/training/controlnet). Describes the official script that [Section 9](#9-training-and-inference-with-diffusers) (training and inference code) corresponds to.

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background: text cannot describe spatial structure, why naive approaches fall short, the idea behind ControlNet | Freeze the original model and add a side branch that starts from zero |
| 2 | Notation | $$z_t, t, c_{\text{text}}, c_{\text{f}}, r_i, s$$ and the matching Diffusers argument names |
| 3 | What ControlNet solves, and why not fine-tune directly or concatenate the input | Keep every ability of the original model while learning to follow the condition image |
| 4 | Structure and formulas: frozen backbone + trainable copy + zero convolutions; why zero convolutions can learn (with a hand calculation) | Step 0 equals the original model; zero weights still get gradients, and the parts start up one after another |
| 5 | Minimal implementation: first check with linear layers, then add ControlNet to the Tiny U-Net from [the DDPM post](/deep-learning/en/ddpm-from-scratch/) (with two hand-drawn structure diagrams) | Copy first, then freeze; frozen is not the same as `no_grad` |
| 6 | Experiments: train a ControlNet on FashionMNIST with edge maps and observe sudden convergence, the effect of zero initialization, and control strength | Takes off suddenly after about 300 steps; random initialization takes off later |
| 7 | The exact ControlNet on SD 1.5: condition encoder, 12 + 1 zero convolutions, parameter count | 361M parameters, about 42% of the U-Net |
| 8 | Inference: control scale, CFG, guess mode, multiple ControlNets, time-windowed control | Control scale governs the condition image, CFG governs the text |
| 9 | Training and inference with Diffusers | Drop the prompt 50% of the time; condition image range $$[0, 1]$$ |
| 10 | How to prepare different condition images | Use the same preprocessing for training and inference |
| 11 | Related methods | T2I-Adapter, ControlNet-XS, IP-Adapter, etc. |
| 12–14 | Summary, self-check, key takeaways | |

### Prerequisites

- **Training and sampling of diffusion models**: the MSE noise-prediction loss, DDIM sampling and CFG; see [DDPM from scratch](/deep-learning/en/ddpm-from-scratch/) and [the DDIM post](/deep-learning/en/ddim/).
- **U-Net and skip connections**: features from each encoder layer are sent to the decoder through skip connections, and ControlNet's residuals are added onto these skips; see [the neural network basics post, Section 12.2](/deep-learning/en/nn-basics/#122-u-net).
- **Stable Diffusion**: the text-to-image U-Net in latent space; see [the Stable Diffusion post](/deep-learning/en/stable-diffusion/) and [the LDM post](/deep-learning/en/latent-diffusion/).
- **Backpropagation**: the weight gradient of a layer equals the output gradient times the input; see [the neural network basics post](/deep-learning/en/nn-basics/).

## 1. Background

Text-to-image models such as Stable Diffusion already draw convincing pictures, but "drawing well" and "drawing exactly what you want" are two different things. This section first explains where the problem lies, then looks at why the two most obvious fixes do not work, and finally at what makes the ControlNet idea clever. The details of the later sections get only a one-line preview here, with a link.

### 1.1 Text cannot describe precise spatial structure

Suppose you want a person in the picture to have "the left hand raised above the head and the body leaning slightly right", or you want an object's outline and the depth of foreground and background to match a sketch you already have. Text barely helps here: even a very long prompt cannot say where each pixel should go. This kind of information is naturally an image, so the most natural way to provide it is to **give the model another image of the same size as the output** (an edge map, a depth map, a human skeleton, and so on) and require the generated result to follow it at every position. The difficulty is that this model originally only reads text, and now it must also understand an image (details in [Section 3.1](#31-text-decides-what-to-draw-the-condition-image-decides-how-to-arrange-it)).

### 1.2 Why the naive approaches fall short

Two approaches come to mind first:

- **Train a model with the condition image from scratch.** The cost is as large as training Stable Diffusion itself, and every new type of condition image means starting over.
- **Concatenate the condition image to the input and fine-tune the whole model.** Paired data with conditions is far smaller than the image-text data used to train the original model, and fine-tuning a huge network easily leads to [overfitting](/deep-learning/en/nn-basics/#81-underfitting-overfitting-and-generalization), which hurts both image quality and text understanding. Concatenation also changes the number of input channels of the first layer, so the new weights can only be randomly initialized, and the original model is broken from the very start (numbers and details in [Section 3.2](#32-why-not-fine-tune-the-whole-model-directly)).

What the two approaches have in common is that learning a new skill puts existing skills at risk.

### 1.3 Freeze the original model and add a branch that starts from zero

ControlNet's idea is to leave the original model alone. The original model is frozen as a whole and keeps all its drawing ability. Separately, a part of it is copied to serve as a "control branch" that learns only how to read the condition image. The branch's output is then added back to the original model through convolutions that are **initialized to all zeros**. At the start of training this branch outputs nothing, so the model is **exactly the same** as before, and training starts from this point and gradually learns to "modify the features according to the condition image". The figure below shows what this looks like on one block. For the full structure see [Section 4](#4-structure-and-formulas), and for why a zero convolution can still learn when it is all zeros see [Section 4.4](#44-why-all-zero-weights-can-still-learn).

<figure class="ddpm-fig">
<svg viewBox="0 0 760 250" role="img" aria-label="One ControlNet block: the frozen layer, the trainable copy and two zero convolutions">
  <defs><marker id="bgc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <text x="40" y="58" class="lane">x</text>
  <path d="M55,52 L200,52" stroke="#667085" stroke-width="1.5" marker-end="url(#bgc)"/>
  <rect x="205" y="30" width="170" height="44" rx="6" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="290" y="50" text-anchor="middle">F: pretrained layer</text>
  <text x="290" y="66" text-anchor="middle" class="sm">frozen</text>
  <path d="M377,52 L560,52" stroke="#667085" stroke-width="1.5" marker-end="url(#bgc)"/>
  <circle cx="575" cy="52" r="13" fill="#fff" stroke="#667085"/><text x="575" y="57" text-anchor="middle">+</text>
  <path d="M589,52 L690,52" stroke="#667085" stroke-width="1.5" marker-end="url(#bgc)"/>
  <text x="700" y="58" class="lane">y</text>
  <path d="M100,52 L100,170 L174,170" stroke="#667085" stroke-width="1.5" fill="none" marker-end="url(#bgc)"/>
  <text x="40" y="232" class="lane">c</text>
  <path d="M55,226 L80,226" stroke="#667085" stroke-width="1.5"/>
  <rect x="80" y="205" width="60" height="40" rx="6" fill="#fef3f2" stroke="#d92d20"/>
  <text x="110" y="230" text-anchor="middle" class="sm">zero conv</text>
  <path d="M140,225 L190,225 L190,186" stroke="#667085" stroke-width="1.5" fill="none" marker-end="url(#bgc)"/>
  <circle cx="190" cy="170" r="13" fill="#fff" stroke="#667085"/><text x="190" y="175" text-anchor="middle">+</text>
  <path d="M204,170 L230,170" stroke="#667085" stroke-width="1.5" marker-end="url(#bgc)"/>
  <rect x="235" y="148" width="170" height="44" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="320" y="168" text-anchor="middle">copy of F</text>
  <text x="320" y="184" text-anchor="middle" class="sm">trainable, starts from F's weights</text>
  <path d="M407,170 L450,170" stroke="#667085" stroke-width="1.5" marker-end="url(#bgc)"/>
  <rect x="455" y="150" width="60" height="40" rx="6" fill="#fef3f2" stroke="#d92d20"/>
  <text x="485" y="175" text-anchor="middle" class="sm">zero conv</text>
  <path d="M515,170 L575,170 L575,67" stroke="#667085" stroke-width="1.5" fill="none" marker-end="url(#bgc)"/>
  <text x="590" y="130" class="sm">At the start of training this</text>
  <text x="590" y="146" class="sm">branch outputs 0, so y is</text>
  <text x="590" y="162" class="sm">identical to the original model</text>
</svg>
<figcaption>ControlNet on one block (a simplified version of [Section 4.1](#41-controlnet-on-one-block)). The condition image c goes through a zero convolution and is added to the copy's input, and the copy's output goes through another zero convolution and is added back to the original layer's output. The weights and biases of both zero convolutions are initialized to 0.</figcaption>
</figure>

### 1.4 What you should know after reading

After reading the whole post, you should be able to answer: why freezing the original model and adding a branch is more stable than fine-tuning directly; why a zero convolution guarantees that step 0 equals the original model and why it can still learn ([Section 4](#4-structure-and-formulas)); how to implement and train it from scratch on a small model ([Section 5](#5-minimal-implementation-tiny-controlnet), [Section 6](#6-experiments-training-a-canny-controlnet-on-fashionmnist)); what the exact structure on SD 1.5 looks like ([Section 7](#7-the-exact-controlnet-on-sd-15)); and how to use knobs such as control scale and CFG at inference time ([Section 8](#8-inference-control-scale-cfg-and-how-they-combine)).

## 2. Notation

| Symbol | Meaning | Code variable | Shape (SD 1.5, 512×512) |
|---|---|---|---|
| $$z_t$$ | Noisy latent (in the Tiny version, the noisy image $$x_t$$) | `x_t` / `sample` | `[B, 4, 64, 64]` |
| $$t$$ | Timestep | `t` | `[B]` |
| $$c_{\text{text}}$$ | Text condition | `encoder_hidden_states` | `[B, 77, 768]` |
| $$c_{\text{f}}$$ | Spatial condition image (edges, depth, pose, ...) | `cond` / `controlnet_cond` | `[B, 3, 512, 512]`, range $$[0, 1]$$ |
| $$r_i$$ | Control residual on the $$i$$-th skip | `down_residuals[i]` | Same shape as the $$i$$-th skip |
| $$r_{\text{mid}}$$ | Control residual of the middle block | `mid_residual` | `[B, 1280, 8, 8]` |
| $$s$$ | Control strength | `control_scale` / `controlnet_conditioning_scale` | Scalar |
| $$\mathcal F(\cdot;\Theta)$$, $$\Theta_c$$ | A frozen module and its parameters; the parameters of the trainable copy | Layers in `base`, copies in `control` | |
| $$\mathcal Z(\cdot;\Theta_{z1})$$, $$\mathcal Z(\cdot;\Theta_{z2})$$ | Zero convolutions on the input side and output side | `cond_zero`, `skip_zero` / `mid_zero` | |
| $$h_i$$, $$h_{\text{mid}}$$ | The $$i$$-th skip and the middle-block output of the frozen U-Net | `skips[i]`, `x` | Same shape as $$r_i$$, $$r_{\text{mid}}$$ |

In Section 4.1, $$x$$, $$y$$ and $$c$$ are the input feature, output feature and (encoded) condition of a module, following the notation of the ControlNet paper; in the code of Section 5, `c` means the base channel count instead.

## 3. What problem ControlNet solves

### 3.1 Text decides what to draw, the condition image decides how to arrange it

| Condition type | What it controls | Example |
|---|---|---|
| Class, text | Content and semantics | "a dog running on the beach" |
| Spatial condition image | Layout and geometry | A person on the left of the frame raising the right hand; the outline of an object; the depth of foreground and background; which class each region belongs to |

The condition image is **pixel-aligned** with the output: the information at position $$(i, j)$$ of the condition image constrains what appears near position $$(i, j)$$ of the output. Text can hardly express this kind of constraint, while it is very natural for a convolutional network.

### 3.2 Why not fine-tune the whole model directly

The most direct idea is to collect paired "condition image, image" data, concatenate the condition image to the U-Net input (for example `torch.cat([z_t, cond], dim=1)`), and fine-tune the whole network. The problems are:

- **The data gap is too large.** Stable Diffusion was trained on billions of image-text pairs, while a Canny or pose dataset usually has only tens of thousands to a few million pairs. Fine-tuning the whole 860M-parameter U-Net on such a small dataset easily leads to **overfitting** (see [the neural network basics post, Section 8.1](/deep-learning/en/nn-basics/#81-underfitting-overfitting-and-generalization)) **and catastrophic forgetting**, so image quality and text understanding get worse together.
- **The input layer changes.** Concatenation changes the number of input channels of the first convolution, and the new weights of this layer can only be randomly initialized, which damages the original model right at the start of training.
- **The condition enters only once, at the entrance.** It has to pass through many layers before it can affect the deep features, and the signal may be diluted.

ControlNet's goal is: **lose none of the original model's abilities, and still learn to follow the condition image**. The way to do this is to assign "keeping abilities" and "learning control" to two separate sets of parameters.

### 3.3 What is frozen and what is trained

| Module | State | Notes |
|---|---|---|
| VAE, text encoder | Frozen | Same as in SD training |
| Original U-Net (all of it) | **Frozen**, but still runs forward | The final noise prediction is still its output |
| Trainable copy (encoder + middle block) | Trained | Initialized with the original U-Net's weights |
| Condition encoder | Trained | Newly created; turns the condition image into features |
| Zero convolutions | Trained | Newly created; initialized to 0 |

"Frozen" only means that the optimizer does not update these parameters. **The forward computation is not skipped at all**, and the gradient must still flow from the loss through the frozen decoder back to the control residuals (see pitfall 2 in [Section 5.3](#53-combining-it-with-the-frozen-u-net)).

## 4. Structure and formulas

### 4.1 ControlNet on one block

Write a module in the network (for example a group of ResBlocks) as $$\mathcal{F}(\cdot;\Theta)$$, with input feature $$x$$ and output $$y = \mathcal{F}(x;\Theta)$$. ControlNet does three things to it: freeze $$\Theta$$; copy the parameters as $$\Theta_c$$, the trainable copy; and add two zero convolutions $$\mathcal{Z}(\cdot;\Theta_{z1})$$ and $$\mathcal{Z}(\cdot;\Theta_{z2})$$. The output becomes [[1]](#ref-1):

$$
y_c = \mathcal{F}(x;\Theta) + \mathcal{Z}\Big(\mathcal{F}\big(x + \mathcal{Z}(c;\Theta_{z1});\ \Theta_c\big);\ \Theta_{z2}\Big)
$$

- First term: the frozen original module, kept as is;
- Inside the parentheses: the trainable copy sees "the original input plus the condition that has passed through a zero convolution";
- Second term as a whole: the copy's output passes through another zero convolution and is added back as a residual.

At initialization $$\Theta_{z1} = \Theta_{z2} = 0$$, so $$\mathcal{Z}(\cdot) = 0$$ and $$y_c = y$$: **after adding ControlNet, the model is bit-for-bit identical to the original at step 0**.

### 4.2 Applying it to the whole U-Net

For a U-Net, the "module" is the whole encoder plus the middle block. The trainable copy produces one feature at each resolution; each goes through its own zero convolution and is added to the **corresponding skip connection** and to the **middle block output** of the frozen U-Net:

<figure class="ddpm-fig">
<svg viewBox="0 0 760 420" role="img" aria-label="Overall ControlNet structure">
  <defs><marker id="ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
  <marker id="cr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#d92d20"/></marker></defs>
  <rect x="8" y="8" width="744" height="170" rx="10" fill="#eef4ff" stroke="#c7d7fe"/>
  <text x="20" y="30" class="lane">Frozen U-Net (parameters not updated)</text>
  <rect x="20" y="70" width="80" height="40" rx="7" fill="#fff" stroke="#475467"/><text x="60" y="89" text-anchor="middle">Noisy<tspan x="60" dy="14">latent</tspan></text>
  <rect x="120" y="70" width="70" height="40" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="155" y="94" text-anchor="middle">conv_in</text>
  <rect x="210" y="70" width="90" height="40" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="255" y="94" text-anchor="middle">4 Downs</text>
  <rect x="320" y="120" width="80" height="40" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="360" y="144" text-anchor="middle">Mid</text>
  <rect x="440" y="70" width="90" height="40" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="485" y="94" text-anchor="middle">4 Ups</text>
  <rect x="560" y="70" width="80" height="40" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="600" y="94" text-anchor="middle">conv_out</text>
  <rect x="660" y="70" width="84" height="40" rx="7" fill="#ecfdf3" stroke="#12b76a"/><text x="702" y="89" text-anchor="middle">Predicted<tspan x="702" dy="14">noise</tspan></text>
  <line x1="100" y1="90" x2="118" y2="90" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="190" y1="90" x2="208" y2="90" stroke="#475467" marker-end="url(#ca)"/>
  <path d="M255,110 L255,140 L318,140" fill="none" stroke="#475467" marker-end="url(#ca)"/>
  <path d="M400,140 L485,140 L485,112" fill="none" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="530" y1="90" x2="558" y2="90" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="640" y1="90" x2="658" y2="90" stroke="#475467" marker-end="url(#ca)"/>
  <path d="M255,70 L255,50 L485,50 L485,68" fill="none" stroke="#475467" stroke-dasharray="5 4" marker-end="url(#ca)"/>
  <text x="370" y="35" text-anchor="middle" class="sm">12 skips (+ control residuals)</text>
  <circle cx="370" cy="50" r="9" fill="#fff" stroke="#d92d20"/><text x="370" y="54" text-anchor="middle" style="fill:#d92d20">+</text>
  <circle cx="420" cy="140" r="9" fill="#fff" stroke="#d92d20"/><text x="420" y="144" text-anchor="middle" style="fill:#d92d20">+</text>
  <rect x="8" y="196" width="744" height="216" rx="10" fill="#fffbeb" stroke="#fde68a"/>
  <text x="20" y="218" class="lane">ControlNet (trainable)</text>
  <rect x="20" y="330" width="80" height="40" rx="7" fill="#fff" stroke="#475467"/><text x="60" y="354" text-anchor="middle">Condition</text>
  <rect x="120" y="330" width="90" height="40" rx="7" fill="#fff" stroke="#f79009"/><text x="165" y="348" text-anchor="middle">Cond. encoder</text><text x="165" y="363" text-anchor="middle" class="sm">zero conv last</text>
  <rect x="120" y="260" width="70" height="40" rx="7" fill="#fff" stroke="#f79009"/><text x="155" y="279" text-anchor="middle">conv_in</text><text x="155" y="293" text-anchor="middle" class="sm">copy</text>
  <circle cx="232" cy="280" r="9" fill="#fff" stroke="#475467"/><text x="232" y="284" text-anchor="middle">+</text>
  <rect x="255" y="260" width="90" height="40" rx="7" fill="#fff" stroke="#f79009"/><text x="300" y="279" text-anchor="middle">4 Downs</text><text x="300" y="293" text-anchor="middle" class="sm">copy</text>
  <rect x="370" y="260" width="80" height="40" rx="7" fill="#fff" stroke="#f79009"/><text x="410" y="279" text-anchor="middle">Mid</text><text x="410" y="293" text-anchor="middle" class="sm">copy</text>
  <rect x="300" y="215" width="140" height="30" rx="7" fill="#fef3f2" stroke="#d92d20"/><text x="370" y="235" text-anchor="middle">13 zero convs</text>
  <path d="M60,110 L60,240 L155,240 L155,258" fill="none" stroke="#475467" stroke-dasharray="5 4" marker-end="url(#ca)"/>
  <text x="66" y="234" class="sm">same latent</text>
  <line x1="190" y1="280" x2="221" y2="280" stroke="#475467" marker-end="url(#ca)"/>
  <path d="M210,350 L232,350 L232,291" fill="none" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="100" y1="350" x2="118" y2="350" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="241" y1="280" x2="253" y2="280" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="345" y1="280" x2="368" y2="280" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="300" y1="260" x2="320" y2="247" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="410" y1="260" x2="400" y2="247" stroke="#475467" marker-end="url(#ca)"/>
  <path d="M340,215 L340,62 L362,55" fill="none" stroke="#d92d20" stroke-width="1.6" marker-end="url(#cr)"/>
  <path d="M420,215 L420,151" fill="none" stroke="#d92d20" stroke-width="1.6" marker-end="url(#cr)"/>
  <text x="470" y="290" class="sm">Timestep and text condition go into both</text>
  <text x="470" y="308" class="sm">Copy outputs are residuals only; no decoder</text>
  <text x="470" y="384" class="sm">Red lines: control residuals × control scale</text>
</svg>
<figcaption>The overall data flow of ControlNet. The U-Net on top is entirely frozen; the copy below has only the encoder and the middle block, with no decoder. The red lines are the residuals that pass through zero convolutions and are added to the skips and the middle block output.</figcaption>
</figure>

In formulas: let the $$i$$-th skip of the frozen U-Net be $$h_i$$ and its middle block output be $$h_{\text{mid}}$$, and let ControlNet output the residuals $$r_1, \dots, r_{12}, r_{\text{mid}}$$. The decoder then sees

$$
\tilde h_i = h_i + s \cdot r_i\quad (i = 1, \dots, 12),\qquad
\tilde h_{\text{mid}} = h_{\text{mid}} + s \cdot r_{\text{mid}}
$$

Everything else stays the same: the training objective is still the MSE of noise prediction, and the sampler is still DDPM (see [the diffusion principles post, overall structure](/deep-learning/en/diffusion-study/#11-what-a-diffusion-model-does)), DDIM (see [the DDIM post, Section 3](/deep-learning/en/ddim/#3-constructing-a-reverse-process-that-can-skip-steps)) or DPM-Solver. **ControlNet only changes the computation inside the "noise prediction network" black box.**

$$
\mathcal{L} = \mathbb{E}_{z_0,\,t,\,c_{\text{text}},\,c_{\text{f}},\,\epsilon}\Big[\big\lVert \epsilon - \epsilon_\theta(z_t,\ t,\ c_{\text{text}},\ c_{\text{f}})\big\rVert_2^2\Big]
$$

> **Pitfalls**
>
> 1. **Residuals are added to the skips and the middle block, not to the main path of the encoder.** The frozen U-Net's encoder runs as usual, and the control residuals only affect "what is passed to the decoder". Adding them to the encoder's main path would change the input of every later layer, and that is no longer the ControlNet structure.
> 2. **The copy does not need a decoder.** ControlNet's job is to produce a correction, and the final output is still produced by the frozen decoder. So the copy is only "half a U-Net", with about 42% of the original U-Net's parameters ([Section 7](#7-the-exact-controlnet-on-sd-15)).
> 3. **There is only one condition image, but ControlNet must be recomputed at every step.** The residuals depend on the current $$z_t$$ and $$t$$, so they cannot be computed once and cached; every denoising step needs one extra "half U-Net" pass. The paper reports the training overhead: compared with training SD directly, each iteration uses about 23% more GPU memory and about 34% more time [[1]](#ref-1).

### 4.3 Why zero initialization

If the last layer used the usual random initialization, then at training step 0 the copy would output random residuals, added to 13 places [[1]](#ref-1):

$$
\tilde h_i = h_i + \underbrace{\text{random noise}}_{\text{immediately breaks the original model}}
$$

The output of the original model is scrambled, the first part of training has to be spent "cancelling these random perturbations", and large gradients propagate all the way back to the copy and also disturb the good weights it inherited from the original model. Zero initialization guarantees that the starting point is the original model, and training only adds control on top of it little by little. The experiment in [Section 6.2](#62-zero-initialization-vs-random-initialization) compares the two initializations directly.

Zero initialization is not mathematically necessary: any design in which "the newly added path outputs 0 at the start" achieves the same goal, for example a zero-initialized scalar gate, or initializing the $$B$$ matrix to 0 in LoRA (see [the LoRA post, Section 4](/deep-learning/en/lora/#4-the-lora-formula)). What matters is that property, not the convolution itself.

### 4.4 Why all-zero weights can still learn

A natural question is: when the weights are all 0, is the gradient also 0, so that the parameters cannot be updated? Look at a 1×1 convolution (which is just a per-position linear layer) $$y = W x + b$$. The chain rule gives

$$
\frac{\partial \mathcal{L}}{\partial W} = \frac{\partial \mathcal{L}}{\partial y}\, x^\top,\qquad
\frac{\partial \mathcal{L}}{\partial b} = \frac{\partial \mathcal{L}}{\partial y},\qquad
\frac{\partial \mathcal{L}}{\partial x} = W^\top \frac{\partial \mathcal{L}}{\partial y}
$$

- $$\partial\mathcal{L}/\partial W$$ depends only on the input $$x$$ and the upstream gradient, not on $$W$$ itself. $$x$$ is the feature output by the copy and is not 0, so **the zero convolution has a gradient at the very first step**, and after one step it is no longer 0.
- But $$\partial\mathcal{L}/\partial x = W^\top(\cdot)$$ is exactly 0 when $$W = 0$$: **at the first step, none of the parameters before the zero convolution (the copy, the condition encoder, the input-side zero convolution) receive any gradient**.

Following the same reasoning layer by layer toward the front, the real order of training is:

1. At step 1 only the output-side zero convolutions move;
2. Once they are non-zero, at step 2 the gradient flows into the copy; the input of the input-side zero convolution is the condition feature (not 0), so it also starts to move at step 2;
3. The condition encoder sits **before** the input-side zero convolution, so it has to wait until the input-side zero convolution becomes non-zero and only gets a gradient at step 3.

The code in [Section 5.4](#54-one-training-step) checks step 1, and [the minimal version at the start of Section 5](#5-minimal-implementation-tiny-controlnet) shows step 2.

> **Pitfalls**
>
> 1. **Zero out both the weight and the bias.** If you only zero the weight, the default bias initialization makes the output a non-zero constant, and the model no longer equals the original at step 0.
> 2. **"Zero convolutions learn slowly" is a misunderstanding.** They update at the very first step; in the paper the copy learns at about the same speed as ordinary fine-tuning. What is really slow is the task of "learning to follow the condition image" itself; see "sudden convergence" in [Section 6.1](#61-sudden-convergence).

#### Worked example

A zero convolution is a $$1 \times 1$$ convolution whose weight $$W$$ and bias $$b$$ are both 0. Its output $$y = W x + b$$ is 0 at first, but its gradient is not 0:

$$
\frac{\partial \mathcal L}{\partial W} = \frac{\partial \mathcal L}{\partial y}\, x^\top
$$

It depends only on the input $$x$$ and the output gradient, not on $$W$$ itself. Take a channel with input $$x = (1, 2)$$, output gradient $$0.5$$ and learning rate $$0.1$$: after one SGD step $$W = -0.1 \times 0.5 \times (1, 2) = (-0.05, -0.1)$$, which is no longer 0. From then on this branch starts to affect the output.

Conversely, the layers **before** the zero convolution (the copy) get no gradient at the first step: the gradient has to pass through $$W$$ to go backward, and $$W = 0$$. So in the first few steps of training the parts "start up" one after another (see above).

## 5. Minimal implementation: Tiny ControlNet

This section adds ControlNet to the Tiny U-Net of [the DDPM post, Section 6.4](/deep-learning/en/ddpm-from-scratch/#64-tiny-u-net). The Tiny U-Net has only one downsampling layer, so there is one skip and one middle layer, and ControlNet only needs to output two residuals. The structure is exactly the same as on SD, only small enough to train on a CPU.

#### Minimal version

Use linear layers in place of convolutions to build a minimal "frozen layer + copy + two zero layers", and verify that the output at step 0 is bit-for-bit the same as the original layer, and that the zero layers start to change after an update:

```python
import copy
import torch
import torch.nn as nn

torch.manual_seed(0)
block = nn.Sequential(nn.Linear(8, 8), nn.ReLU())        # a pretrained layer (frozen)
# copy first, then freeze: the copy is trainable
copy_ = copy.deepcopy(block)
block.requires_grad_(False)
# two "zero convs" (linear layers here)
zero_in, zero_out = nn.Linear(8, 8), nn.Linear(8, 8)
for z in (zero_in, zero_out):
    nn.init.zeros_(z.weight)
    nn.init.zeros_(z.bias)

def controlled(x, c):
    return block(x) + zero_out(copy_(x + zero_in(c)))    # y = F(x) + Z(F_copy(x + Z(c)))

x, c, target = torch.randn(16, 8), torch.randn(16, 8), torch.randn(16, 8)
# True: identical to the original at step 0
print(torch.equal(controlled(x, c), block(x)))

params = list(copy_.parameters()) + list(zero_in.parameters()) + list(zero_out.parameters())
opt = torch.optim.SGD(params, lr=0.1)
for step in range(2):
    loss = ((controlled(x, c) - target) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    w_out, w_in = zero_out.weight.abs().sum().item(), zero_in.weight.abs().sum().item()
    print(step, round(w_out, 4), round(w_in, 4))
# After the first update zero_out is no longer 0; zero_in only starts to change
# after zero_out is non-zero (the second update)
```

Recall the forward pass of the Tiny U-Net (`c` is the base channel count):

```text
x_t [B,C,H,W] → encoder → skip [B,c,H,W] → down → bottleneck → h [B,2c,H/2,W/2]
              → up → concat with skip [B,2c,H,W] → decoder → output → ε̂ [B,C,H,W]
```

### 5.1 Zero convolution

```python
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_zero_conv(in_channels, out_channels=None, kernel_size=1):
    """Zero weight and bias: [B, C_in, H, W] → [B, C_out, H, W], output is 0 at init"""
    layer = nn.Conv2d(in_channels, out_channels or in_channels, kernel_size,
                      padding=kernel_size // 2)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer
```

### 5.2 The control branch

<figure class="sd-img">
<a href="/deep-learning/assets/controlnet/tiny_control_branch.png"><img src="/deep-learning/assets/controlnet/tiny_control_branch.png" alt="Flow chart of the Tiny ControlNet control branch"></a>
<figcaption>The control branch: the condition image goes through the condition encoder and a zero convolution and is added to x_t; the sum then runs through the copied encoder, downsampling and bottleneck; each of the two outputs goes through a zero convolution, giving the two residuals to be added back to the U-Net. In the figure, time_cond comes from the shared time embedding; the code below gives the copy its own time MLP, consistent with ControlNet on SD.</figcaption>
</figure>

This corresponds to the formula in [Section 4.1](#41-controlnet-on-one-block): $$\mathcal{Z}(c;\Theta_{z1})$$ is `cond_zero(cond_encoder(cond))`, $$\mathcal{F}(\cdot;\Theta_c)$$ is the copied `encoder → down → bottleneck`, and $$\mathcal{Z}(\cdot;\Theta_{z2})$$ is `skip_zero` and `mid_zero`.

```python
class TinyControlBranch(nn.Module):
    def __init__(self, base_unet, condition_channels=1, hint_channels=16):
        super().__init__()
        c = base_unet.encoder.conv1.out_channels        # base channel count
        in_ch = base_unet.encoder.conv1.in_channels     # number of channels of x_t
        self.time_dim = base_unet.time_dim
        # Θ_c: copy the first half of the original U-Net (same values, independent parameters)
        self.time_mlp = copy.deepcopy(base_unet.time_mlp)
        self.encoder = copy.deepcopy(base_unet.encoder)
        self.down = copy.deepcopy(base_unet.down)
        self.bottleneck = copy.deepcopy(base_unet.bottleneck)
        # Condition encoder: ordinary convolutions with normal initialization
        self.cond_encoder = nn.Sequential(
            nn.Conv2d(condition_channels, hint_channels, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hint_channels, hint_channels, 3, padding=1), nn.SiLU(),
        )
        # Θ_z1: condition → channels of x_t
        self.cond_zero = make_zero_conv(hint_channels, in_ch)
        # Θ_z2: one for each of the two outputs
        self.skip_zero = make_zero_conv(c)
        self.mid_zero = make_zero_conv(2 * c)

    # cond: [B, C_cond, H, W], same resolution as x_t
    def forward(self, x_t, t, cond):
        time_emb = self.time_mlp(sinusoidal_timestep_embedding(t, self.time_dim))
        h = x_t + self.cond_zero(self.cond_encoder(cond))         # x + Z(c)
        skip = self.encoder(h, time_emb)                          # [B, c, H, W]
        mid = self.bottleneck(self.down(skip), time_emb)          # [B, 2c, H/2, W/2]
        # two residuals, both 0 at init
        return self.skip_zero(skip), self.mid_zero(mid)
```

### 5.3 Combining it with the frozen U-Net

<figure class="sd-img">
<a href="/deep-learning/assets/controlnet/tiny_controlnet_framework.png"><img src="/deep-learning/assets/controlnet/tiny_controlnet_framework.png" alt="Flow chart of the full Tiny ControlNet"></a>
<figcaption>The complete data flow of Tiny ControlNet. Orange marks inputs, green marks outputs, purple marks modules and operations, and blue marks intermediate tensors. The upper half is the frozen U-Net and the lower half is the trainable control branch: ctrl_zero_skip is multiplied by ctrl_scale and added to the skip (the feature taken out before downsampling), and then concatenated with the upsampled result and sent into the decoder; ctrl_zero_mid is added to the bottleneck output.</figcaption>
</figure>

The outer model splits up the U-Net's forward pass and inserts one addition at each of two places:

```python
class TinyControlNet(nn.Module):
    def __init__(self, base_unet, condition_channels=1):
        super().__init__()
        # The order matters: copy first, then freeze (see pitfall 1)
        self.control = TinyControlBranch(base_unet, condition_channels)
        self.base = base_unet.requires_grad_(False).eval()

    # training mode only applies to the control branch
    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, x_t, t, cond, control_scale=1.0):
        # trainable branch: two residuals
        r_skip, r_mid = self.control(x_t, t, cond)
        b = self.base
        time_emb = b.time_mlp(sinusoidal_timestep_embedding(t, b.time_dim))
        skip = b.encoder(x_t, time_emb)                        # [B, c, H, W]
        h = b.attention(b.bottleneck(b.down(skip), time_emb))  # [B, 2c, H/2, W/2]
        h = h + control_scale * r_mid                          # h̃_mid = h_mid + s·r_mid
        skip = skip + control_scale * r_skip                   # h̃_skip = h_skip + s·r_skip
        h = torch.cat([b.up(h), skip], dim=1)
        return b.output(b.decoder(h, time_emb))                      # ε̂, [B, C, H, W]
```

> **Pitfalls**
>
> 1. **`deepcopy` first, then freeze.** `copy.deepcopy` copies `requires_grad` along with the weights. If you call `requires_grad_(False)` on the base first and copy afterwards, the copied encoder, down and bottleneck are frozen too, so only the condition encoder and the zero convolutions are actually trained, and ControlNet degrades into a very weak adapter. **This mistake raises no error**, and the loss still goes down, but the control effect is much worse. After building the model, check the trainable parameter count with `sum(p.numel() for p in model.parameters() if p.requires_grad)`.
> 2. **Frozen ≠ `torch.no_grad()`.** The forward pass of the frozen U-Net cannot be wrapped in `no_grad` as a whole: the residual $$r$$ affects the loss through the frozen decoder, so the gradient must flow from the loss through the decoder back to $$r$$. Only computations unrelated to the residuals (VAE encoding, text encoding) can go inside `no_grad`.
> 3. **`model.train()` also switches the frozen base into training mode.** If the base contains Dropout or BatchNorm (see [the neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-four-kinds-of-normalization)), the frozen model will behave differently from the original during training. Override `train()` so that the base is always in `eval()`.
> 4. **The copy needs its own time MLP.** In the hand-drawn diagram both sides share one frozen time encoding, which also works; but ControlNet on SD copies the whole first half, including the time embedding layers, so the copy can learn its own response to time.

### 5.4 One training step

Training is exactly the same as DDPM, except that the condition image is passed in as well, and only trainable parameters go into the optimizer:

```python
def controlnet_training_step(model, optimizer, x0, cond, sched):
    # base stays in eval (see above)
    model.train()
    t = torch.randint(0, sched["betas"].shape[0], (x0.shape[0],), device=x0.device)   # [B]
    noise = torch.randn_like(x0)                                   # ε
    a = sched["sqrt_alpha_bars"][t].view(-1, 1, 1, 1)
    s = sched["sqrt_one_minus_alpha_bars"][t].view(-1, 1, 1, 1)
    x_t = a * x0 + s * noise                                       # x_t = √ᾱ x0 + √(1−ᾱ) ε
    loss = F.mse_loss(model(x_t, t, cond), noise)                  # ‖ε − ε_θ(x_t, t, c)‖²
    optimizer.zero_grad(set_to_none=True)
    # the gradient passes through the frozen decoder to the residuals
    loss.backward()
    optimizer.step()
    return loss.item()


# Give only the trainable parameters to the optimizer
# optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
```

A randomly initialized Tiny U-Net is enough to verify several conclusions of [Section 4.3](#43-why-zero-initialization) and [Section 4.4](#44-why-all-zero-weights-can-still-learn):

```python
torch.manual_seed(0)
base = TinyUNet(in_channels=1, base_channels=32, time_dim=128).eval()
model = TinyControlNet(base)
x_t, t = torch.randn(4, 1, 28, 28), torch.randint(0, 300, (4,))
cond = (torch.rand(4, 1, 28, 28) > 0.8).float()

# 1. Step 0: the output with ControlNet is bit-for-bit the same as the original model
with torch.no_grad():
    assert torch.equal(model(x_t, t, cond), base(x_t, t))

# 2. Copy first, then freeze: only the control branch is trainable, none of the base is
assert all(not p.requires_grad for p in model.base.parameters())
assert all(p.requires_grad for p in model.control.parameters())

# 3. First backward pass: only the output zero convs get gradients; earlier ones get 0
F.mse_loss(model(x_t, t, cond), torch.randn_like(x_t)).backward()
grad = {n: p.grad.abs().sum().item() for n, p in model.control.named_parameters()}
assert grad["skip_zero.weight"] > 0 and grad["mid_zero.weight"] > 0
assert grad["encoder.conv1.weight"] == 0 and grad["cond_zero.weight"] == 0
```

### 5.5 Sampling

The sampler needs no change at all; just swap the "noise prediction network" for the version that takes a condition image. The condition image stays fixed throughout the whole reverse chain:

```python
@torch.no_grad()
def sample_controlnet_ddim(model, cond, sched, num_steps=50, control_scale=1.0):
    model.eval()
    steps = ddim_timesteps(sched["betas"].shape[0], num_steps)      # DDIM post, Section 6
    x = torch.randn(cond.shape[0], 1, *cond.shape[-2:])             # x_T ~ N(0, I)
    for i, t_index in enumerate(steps):
        prev = steps[i + 1] if i + 1 < len(steps) else -1
        t = torch.full((x.shape[0],), t_index, dtype=torch.long)
        eps = model(x, t, cond, control_scale)      # the only change: cond and scale are added
        abar_t = sched["alpha_bars"][t_index]
        abar_s = sched["alpha_bars"][prev] if prev >= 0 else abar_t.new_tensor(1.0)
        x0_hat = (x - (1 - abar_t).sqrt() * eps) / abar_t.sqrt()    # x̂0
        x = abar_s.sqrt() * x0_hat + (1 - abar_s).sqrt() * eps      # one DDIM step with η = 0
    return x
```

## 6. Experiments: training a Canny ControlNet on FashionMNIST

We take the class-conditional Tiny U-Net trained in the DDPM post (FashionMNIST, $$T = 300$$, base channels 48, 460K parameters) as the frozen base. Using OpenCV's Canny (thresholds 50/150), we extract an edge map from every training image as the condition, and train the control branch of [Section 5.2](#52-the-control-branch) (330K trainable parameters, including the copied class embedding):

- Batch 64, AdamW (see [the neural network basics post, Section 7.1](/deep-learning/en/nn-basics/#71-from-sgd-to-adamw)), learning rate $$10^{-4}$$, 3000 steps (about 12 minutes on a CPU);
- As in the paper, the text condition is **dropped with 50% probability** during training; here that means dropping the class label (replacing it with ∅), which forces ControlNet to recognize what the object is from the edge map alone;
- Evaluation: take the edge maps of the first 64 test images as conditions, give no class, generate with 20 DDIM steps, extract Canny edges from the generated images, and compute the F1 against the condition edge maps (allowing a 1-pixel error).

As a reference, a real image against its own edge map gives F1 = 1.0, while a **completely uncontrolled** generated image compared with some other edge map still gets an F1 of about 0.64 (clothes are roughly in the middle of the frame, so some edges always line up by chance). So what we look at below is **how much higher** the F1 is than 0.64, not its absolute value.

### 6.1 Sudden convergence

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/controlnet/samples_over_steps.png" alt="Generation results during training for the same edge maps and the same initial noise">
  <figcaption>The first row is the condition edge maps and the last row is the original images; each row in between is the result generated at training step N with the same $$x_T$$ and no class given.</figcaption>
</figure>

Several observations [[1]](#ref-1):

- **Step 0 and step 200 look almost identical**, both equal to the frozen base's unconditional generation. This is exactly the effect of the zero convolutions: at the start of training ControlNet has no influence on the output at all, and the base's generation ability is kept as is, so it is not "broken" first by the addition of a new branch.
- **Around step 300 it suddenly starts to learn**: the F1 computed on the 64 evaluation images (the curve in [Section 6.2](#62-zero-initialization-vs-random-initialization)) stays around 0.62 for the first 250 steps, starts to rise at step 300, and reaches 0.79 by step 600; the 8 samples in the figure above gradually match their outlines between steps 400 and 600, with shoes and trousers first. The paper calls this *sudden convergence* (on SD it usually appears within 10K steps: for the first few thousand steps it looks as if "nothing has been learned", and then at some step the model suddenly starts to follow the condition image). The reason is that the zero convolutions' weights first have to grow from 0 to a certain size before the residuals have a real effect on the output; until then the loss hardly moves.
- After 3000 steps the outlines mostly match, but textures (the "Lee" lettering, plaid shirts) do not appear: the edge map only says "where there are edges", and the Tiny base itself cannot draw such fine textures.

### 6.2 Zero initialization vs. random initialization

Replace the two output zero convolutions `skip_zero` and `mid_zero` with ordinary random initialization (`cond_zero` stays zero), keep everything else unchanged, and train for 1500 steps:

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/controlnet/f1_curve.png" alt="Edge F1 versus training step for zero and random initialization">
  <figcaption>Edge F1 as a function of training step. Dashed line: the level without control (the generated images compared against mismatched edge maps).</figcaption>
</figure>

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/controlnet/step0_zero_vs_random.png" alt="Generation results at step 0 for zero and random initialization">
  <figcaption>Generation results at step 0 (before any training): with zero initialization the output is exactly the base; with random initialization it is already perturbed by some random residuals.</figcaption>
</figure>

- With zero initialization the model takes off at about step 300, while with random initialization it only does so after about step 750, **more than twice as late**; at step 1500 the zero-initialized model reaches 0.84 and the randomly initialized one 0.83, so the latter catches up later in training.
- In such a small model the initial perturbation from random initialization is not large and the images are not completely destroyed, so the difference shows up mainly in the "takeoff time". In a large model like SD, 13 random residuals are injected into every skip of the U-Net at the same time, and the initial output turns directly into noise or color blocks; the early gradients are then mostly spent "pushing the residuals back down". This is exactly why the paper chose zero convolutions.
- Note that this is a small CPU experiment with a single random seed, and the exact step counts fluctuate with the seed; it only shows the trend.

### 6.3 Control scale

At inference time we multiply the residuals by a coefficient $$s$$ ([Section 8.1](#81-control-scale-and-cfg-are-two-independent-knobs)), and sweep $$s$$ with the model trained for 3000 steps and the same set of $$x_T$$:

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/controlnet/control_scale_sweep.png" alt="Generation results under different control scales">
  <figcaption>The same edge maps and the same $$x_T$$, with only the control scale changed.</figcaption>
</figure>

| control scale | 0 | 0.25 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| Edge F1 (8 images) | 0.68 | 0.72 | 0.78 | 0.88 | 0.94 | 0.97 |

- $$s = 0$$ reduces exactly to the base (the first row matches step 0 in the figure of [Section 6.1](#61-sudden-convergence)), and the larger $$s$$ is, the closer the result follows the edge map. This table uses only the first 8 images of the evaluation set, so the 0.68 at $$s = 0$$ differs from the 0.62 at step 0 in the F1 curve (64 images): both are the base's own output, and the difference comes only from the number of samples.
- $$s > 1$$ is a setting not seen during training: here the edges fit better, but brightness and texture start to look "hard" (trousers get thinner, colors get darker). On SD, typical symptoms of a too-large scale are oversaturation and brittle textures, so in practice it is usually tuned between 0.5 and 1.2.

> **Pitfalls (experiments)**
>
> 1. **Do not read the absolute F1 value.** Even without control the F1 is about 0.64, so compare against the "mismatched edge maps" baseline; without this comparison it is easy to think that step 0 already has "60% of the control effect".
> 2. **If the loss and the samples do not move for the first few hundred steps, it does not mean the code is wrong.** This is the normal behavior of zero convolutions plus sudden convergence; to judge whether the code is correct, use the checks of [Section 5.4](#54-one-training-step) (the initial output equals the base, and at the first step the gradient lands only on the output zero convolutions).
> 3. **Fix $$x_T$$ and the condition images when evaluating.** Otherwise the differences between steps are drowned out by sampling noise.
> 4. **Do not skip class dropout.** If the class is always given during training, ControlNet gets lazy and relies on the class information, and then cannot control the output when no class is given at inference time; this corresponds to the paper's practice of dropping the prompt 50% of the time ([Section 9.2](#92-one-training-step)).

## 7. The exact ControlNet on SD 1.5

The Tiny version and the SD 1.5 version differ in only three ways: the U-Net is the large 4-level U-Net in latent space; the condition image is 8 times larger than the latent, so it needs a condition encoder that downsamples; and there are not 2 residuals but 12 + 1. The code below directly reuses `SD15UNet` and its blocks from [the Stable Diffusion post, Section 7](/deep-learning/en/stable-diffusion/#7-the-exact-sd-15-u-net-module-by-module). [[2]](#ref-2)

### 7.1 Condition encoder: reducing a 512×512 condition image to 64×64

The condition image is `[B, 3, 512, 512]` in pixel space, while the U-Net works on a latent of `[B, 4, 64, 64]`. ControlNet uses a very small convolutional network to reduce the condition image by a factor of 8, outputs 320 channels, and adds the result to the output of the copy's `conv_in` (corresponding to $$x + \mathcal{Z}(c)$$ in the formula of [Section 4.1](#41-controlnet-on-one-block)). Note that it **does not go through the VAE** (see [the VAE post, Section 4](/deep-learning/en/generative-models-1-vae/#4-the-vae-derivation)): the condition image is encoded directly in pixel space by this small network.

```text
cond [B,3,512,512] → conv 3→16 → (conv 16→16, conv 16→32 stride 2) → [B,32,256,256]
                   → (conv 32→32, conv 32→96 stride 2) → [B,96,128,128]
                   → (conv 96→96, conv 96→256 stride 2) → [B,256,64,64]
                   → zero conv 3×3 256→320 → [B,320,64,64]
```

```python
class ControlNetConditioningEmbedding(nn.Module):
    """Condition [B, 3, 8h, 8w] → [B, 320, h, w]: three stride-2 convs, down to latent size"""
    def __init__(self, cond_channels=3, block_channels=(16, 32, 96, 256), out_channels=320):
        super().__init__()
        self.conv_in = nn.Conv2d(cond_channels, block_channels[0], 3, padding=1)
        blocks = []
        for c_in, c_out in zip(block_channels[:-1], block_channels[1:]):
            blocks.append(nn.Conv2d(c_in, c_in, 3, padding=1))              # same resolution
            # halve the resolution
            blocks.append(nn.Conv2d(c_in, c_out, 3, padding=1, stride=2))
        self.blocks = nn.ModuleList(blocks)
        # The last layer is zero-initialized
        self.conv_out = make_zero_conv(block_channels[-1], out_channels, kernel_size=3)

    def forward(self, cond):
        h = F.silu(self.conv_in(cond))
        for block in self.blocks:
            h = F.silu(block(h))
        return self.conv_out(h)                       # always 0 at initialization
```

### 7.2 ControlNet itself: 13 zero convolutions

The encoder of the SD 1.5 U-Net pushes 12 skips onto a stack (see the table in [Section 7.5 of the SD post](/deep-learning/en/stable-diffusion/#75-sd15downblock-2-layers-stores-2-to-3-skips)). ControlNet gives each skip a 1×1 zero convolution with a matching channel count, plus one more for the middle block:

| Residual | Source (position in the copy) | Shape (512×512) |
|---|---|---|
| 1 | `conv_in` (with the condition added) | `[B, 320, 64, 64]` |
| 2, 3, 4 | The two layers and the downsampling of DownBlock 1 | `[B, 320, 64, 64]` ×2, `[B, 320, 32, 32]` |
| 5, 6, 7 | The two layers and the downsampling of DownBlock 2 | `[B, 640, 32, 32]` ×2, `[B, 640, 16, 16]` |
| 8, 9, 10 | The two layers and the downsampling of DownBlock 3 | `[B, 1280, 16, 16]` ×2, `[B, 1280, 8, 8]` |
| 11, 12 | The two layers of DownBlock 4 | `[B, 1280, 8, 8]` ×2 |
| mid | MidBlock | `[B, 1280, 8, 8]` |

```python
class SD15ControlNet(nn.Module):
    def __init__(self, unet, cond_channels=3):
        super().__init__()
        # 1. Copy the first half of the U-Net: time MLP, conv_in, 4 DownBlocks, MidBlock
        self.time_mlp = copy.deepcopy(unet.time_mlp)
        self.conv_in = copy.deepcopy(unet.conv_in)
        self.down_blocks = copy.deepcopy(unet.down_blocks)
        self.mid_block = copy.deepcopy(unet.mid_block)
        # 2. Condition encoder (new; the last layer is zero-initialized)
        self.cond_embedding = ControlNetConditioningEmbedding(cond_channels)
        # 3. One zero conv per skip (12), channels matching the U-Net's skips; one more for mid
        skip_channels = [320] * 4 + [640] * 3 + [1280] * 5
        self.zero_convs = nn.ModuleList([make_zero_conv(c) for c in skip_channels])
        self.mid_zero_conv = make_zero_conv(1280)

    def forward(self, sample, timesteps, encoder_hidden_states, cond, scale=1.0):
        timesteps = torch.as_tensor(timesteps, device=sample.device)
        timesteps = timesteps.reshape(-1).expand(sample.shape[0])
        temb = self.time_mlp(sinusoidal_timestep_embedding(timesteps, 320).to(sample.dtype))
        # x + Z(c): the condition is added after conv_in
        x = self.conv_in(sample) + self.cond_embedding(cond)
        skips = [x]
        for block in self.down_blocks:
            # the text goes into the copy too
            x, new_skips = block(x, temb, encoder_hidden_states)
            skips.extend(new_skips)
        x = self.mid_block(x, temb, encoder_hidden_states)
        # r_1 … r_12
        down_residuals = [scale * zc(s) for zc, s in zip(self.zero_convs, skips)]
        mid_residual = scale * self.mid_zero_conv(x)                                 # r_mid
        return down_residuals, mid_residual
```

The frozen U-Net only needs two extra additions in its forward pass. The `UNet2DConditionModel` in Diffusers receives them through the two arguments `down_block_additional_residuals` and `mid_block_additional_residual`:

```python
def unet_forward_with_control(unet, sample, timesteps, encoder_hidden_states,
                              down_residuals=None, mid_residual=None):
    """SD15UNet.forward from SD post Section 6.8, with just two extra additions"""
    timesteps = torch.as_tensor(timesteps, device=sample.device)
    timesteps = timesteps.reshape(-1).expand(sample.shape[0])
    temb = unet.time_mlp(sinusoidal_timestep_embedding(timesteps, 320).to(sample.dtype))
    x = unet.conv_in(sample)
    skips = [x]
    for block in unet.down_blocks:
        x, new_skips = block(x, temb, encoder_hidden_states)
        skips.extend(new_skips)
    if down_residuals is not None:
        skips = [h + r for h, r in zip(skips, down_residuals)]        # h̃_i = h_i + s·r_i
    x = unet.mid_block(x, temb, encoder_hidden_states)
    if mid_residual is not None:
        x = x + mid_residual  # h̃_mid = h_mid + s·r_mid
    for block in unet.up_blocks:
        x = block(x, skips, temb, encoder_hidden_states)
    return unet.conv_out(F.silu(unet.conv_norm_out(x)))
```

Check the shapes and the zero initialization (using a small 16×16 latent, so the condition image is 128×128):

```python
unet = SD15UNet().eval()
controlnet = SD15ControlNet(unet)            # copy first
unet.requires_grad_(False)                   # then freeze
print(sum(p.numel() for p in controlnet.parameters()))     # 361279120

z = torch.randn(1, 4, 16, 16)
context = torch.randn(1, 77, 768)
cond = torch.rand(1, 3, 128, 128)            # the condition image is 8 times the latent size
with torch.no_grad():
    down_res, mid_res = controlnet(z, 500, context, cond)
    # (320,16,16)×3, (320,8,8), (640,8,8)×2, ...
    print([tuple(r.shape[1:]) for r in down_res])
    same = torch.equal(unet_forward_with_control(unet, z, 500, context, down_res, mid_res),
                       unet(z, 500, context))
print(same)                                  # True: identical to the original U-Net at step 0
```

Parameter count:

| Part | Parameters |
|---|---|
| Copied first half (time MLP, conv_in, 4 DownBlocks, MidBlock) | 348,712,960 |
| Condition encoder | 1,086,480 |
| 13 zero convolutions | 11,479,680 |
| **Total** | **361,279,120** (about 42% of the U-Net's 860M) |

> **Pitfalls**
>
> 1. **The condition image does not go into the VAE.** It enters ControlNet's own condition encoder directly as pixels (`[0, 1]`); only the target image is encoded into a latent by the VAE. The size must be exactly 8 times the latent, otherwise it will not line up when added to the output of `conv_in`.
> 2. **ControlNet also sees the text.** The cross-attention in the copy (see [the LDM post, Section 8.1](/deep-learning/en/latent-diffusion/#81-cross-attention-a-general-interface-for-conditions)) receives `encoder_hidden_states` as usual. So for the same edge map, different prompts give different residuals.
> 3. **The number, order, channels and resolution of the residuals must match the U-Net's skips one to one.** To switch to a base with a different number of layers or channels (for example SDXL), ControlNet must be copied and retrained from that base; you cannot just change ControlNet's configuration. The ControlNet for SD 1.5 also cannot be plugged directly into SD 2.x (the text dimension changes from 768 to 1024).
> 4. **DownBlock 4, at the lowest resolution, has no attention, and its two residuals also come from ResBlocks**, exactly as in the base U-Net, because the copy is made from it.

## 8. Inference: control scale, CFG and how they combine

### 8.1 Control scale and CFG are two independent knobs

| | What it controls | Where it acts | Typical value |
|---|---|---|---|
| control scale $$s$$ | The strength of the condition image's constraint | Residuals are multiplied by $$s$$ before being added back to the U-Net | 0.5–1.5 (default 1) |
| CFG scale $$w$$ | The strength of the text | A linear combination of two noise predictions | 7.5 |

When both are used, the default is to **add the same control residuals in both the conditional and the unconditional U-Net forward passes**:

$$
\hat\epsilon = \epsilon_\theta(z_t, t, c_{\text{neg}}, c_{\text{f}}) + w\,\big(\epsilon_\theta(z_t, t, c_{\text{text}}, c_{\text{f}}) - \epsilon_\theta(z_t, t, c_{\text{neg}}, c_{\text{f}})\big)
$$

So the condition image affects both branches. CFG (see [the DDPM post, Section 10.2](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg)) amplifies only "the difference brought by the text", and the spatial structure is determined by the residuals that both sides share.

### 8.2 Guess mode: what to do without a prompt

If no prompt is given at all (only the condition image), the text of both branches in the formula above is the empty string, so CFG has nothing to amplify, and ControlNet also loses the text hint. The paper's solution (called `guess_mode=True` in Diffusers) is:

1. **Add the residuals only to the conditional branch** and not to the unconditional one, so that what CFG amplifies is "the difference brought by the condition image";
2. But this amplifies too strongly, so **weight the residuals by resolution**: the shallower the layer (the higher the resolution), the smaller the weight. The paper's weights follow the idea $$w_i = 64 / h_i$$ ($$h_i$$ is the side length of that layer); Diffusers instead uses 13 coefficients spaced log-uniformly from 0.1 to 1.0, multiplied in turn onto the 12 skip residuals and the middle block residual.

```python
# Residual weights in guess mode (Diffusers): small for shallow layers, large for deep
scales = torch.logspace(-1, 0, 13)          # [0.1, 0.12, ..., 1.0]
# down_residuals = [r * s for r, s in zip(down_residuals, scales[:12])]
# mid_residual = mid_residual * scales[12]
# and added only to the conditional half of the CFG batch
```

Here ControlNet has to "guess" the content from the condition image alone (for example guess that a room's depth map is a bedroom), which is why it is called guess mode.

### 8.3 Applying control only during part of the timesteps

The early reverse steps decide the overall layout and the late ones decide the details. The `control_guidance_start` / `control_guidance_end` arguments in Diffusers let ControlNet act only within one interval of the sampling progress (for example 0 to 0.6: fix the structure first, then let the model fill in the details freely):

```python
def control_scale_at(step_index, num_steps, scale, start=0.0, end=1.0):
    # 0 = first step (most noise), close to 1 = last step
    progress = step_index / num_steps
    return scale if start <= progress < end else 0.0
```

### 8.4 Multiple ControlNets

When using pose, depth and edges together, each condition uses its own ControlNet, and the residuals at the same position are **summed with weights** before being added back to the U-Net:

$$
\tilde h_i = h_i + \sum_k s_k\, r_i^{(k)},\qquad
\tilde h_{\text{mid}} = h_{\text{mid}} + \sum_k s_k\, r_{\text{mid}}^{(k)}
$$

```python
def combine_residuals(controlnets, conds, scales, sample, t, text):
    total_down, total_mid = None, None
    for net, cond, s in zip(controlnets, conds, scales):
        # each is already multiplied by its own s_k
        down, mid = net(sample, t, text, cond, scale=s)
        if total_down is None:
            total_down = down
        else:
            total_down = [a + b for a, b in zip(total_down, down)]
        total_mid = mid if total_mid is None else total_mid + mid
    return total_down, total_mid
```

> **Pitfalls**
>
> 1. **Multiple condition images must come from the same spatial layout.** If the pose says the person is on the left and the edge map says the person is on the right, the residuals cancel each other and the result often resembles neither, and artifacts are likely. When they conflict, lower the $$s_k$$ of the secondary condition, or let it act only during some of the timesteps.
> 2. **A too-large control scale "traces outlines".** The structure is followed very rigidly, but texture and lighting get worse, and the lines of the condition image may even be drawn directly into the picture; a too-small scale ignores the condition image. $$s$$ changes no parameters, so you can adjust it freely on every inference.
> 3. **Every additional ControlNet adds one more "half U-Net" forward pass at each step.** With two ControlNets, inference costs about twice as much as the original.

## 9. Training and inference with Diffusers

### 9.1 Inference

```python
import cv2
import numpy as np
import torch
from PIL import Image
from diffusers import (ControlNetModel, StableDiffusionControlNetPipeline,
                       UniPCMultistepScheduler)

# 1. Prepare the condition image: Canny edges, one channel copied to 3 channels
#    A PIL image with range [0, 255] (the pipeline divides by 255 internally)
image = np.array(Image.open("input.png").convert("RGB").resize((512, 512)))
edges = cv2.Canny(image, 100, 200)                          # [512, 512], 0 or 255
cond_image = Image.fromarray(np.stack([edges] * 3, axis=-1))

# 2. Load: the full SD 1.5 repository + a Canny ControlNet
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=controlnet,
    torch_dtype=torch.float16,
).to("cuda")
# about 20 steps are enough
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

# 3. Generate
out = pipe(
    prompt="a futuristic building at sunset, high quality",
    negative_prompt="blurry, low quality",
    image=cond_image,
    num_inference_steps=20,
    guidance_scale=7.5,                       # CFG, controls the text
    controlnet_conditioning_scale=1.0,        # control scale, controls the condition image
    control_guidance_start=0.0, control_guidance_end=1.0,
    generator=torch.Generator("cpu").manual_seed(0),
).images[0]
```

With multiple ControlNets, pass a list for `controlnet`, and pass lists of the same length for `image` and `controlnet_conditioning_scale`; internally the pipeline does exactly the weighted sum of [Section 8.4](#84-multiple-controlnets). [[3]](#ref-3)

### 9.2 One training step

Compared with one SD training step ([the SD post, Section 8](/deep-learning/en/stable-diffusion/#8-one-training-step)), there is only the extra forward pass of ControlNet, and passing its outputs to the frozen U-Net:

```python
import torch
import torch.nn.functional as F
from diffusers import ControlNetModel

# controlnet = ControlNetModel.from_unet(unet)   # copies the first half; zero convs start at 0
# vae / text_encoder / unet all requires_grad_(False)
# Put only controlnet.parameters() in the optimizer

def controlnet_sd_training_step(batch, vae, text_encoder, unet, controlnet,
                                noise_scheduler):
    # batch["pixel_values"]: target image [B, 3, 512, 512], range [-1, 1]
    # batch["conditioning_pixel_values"]: condition image [B, 3, 512, 512], range [0, 1]
    # batch["input_ids"]: [B, 77]; some captions are replaced by "" (see pitfall 2)
    # This part is unrelated to the residuals, so it can use no_grad
    with torch.no_grad():
        latents = vae.encode(batch["pixel_values"]).latent_dist.sample()
        latents = latents * vae.config.scaling_factor
        text = text_encoder(batch["input_ids"])[0]  # [B, 77, 768]

    noise = torch.randn_like(latents)
    num_t = noise_scheduler.config.num_train_timesteps
    t = torch.randint(0, num_t, (latents.shape[0],), device=latents.device)
    noisy = noise_scheduler.add_noise(latents, noise, t)             # z_t

    down_res, mid_res = controlnet(
        noisy, t, encoder_hidden_states=text,
        controlnet_cond=batch["conditioning_pixel_values"], return_dict=False)
    # frozen, but not under no_grad
    pred = unet(noisy, t, encoder_hidden_states=text,
                down_block_additional_residuals=down_res,
                mid_block_additional_residual=mid_res).sample
    return F.mse_loss(pred.float(), noise.float())                   # SD 1.5 uses ε-prediction
```

For full training (multiple GPUs, mixed precision, gradient accumulation, resuming from checkpoints, validation), use the official Diffusers ControlNet training script directly; its core is the step above.

> **Pitfalls**
>
> 1. **The target image and the condition image have different value ranges.** The target image goes into the VAE and is normalized to $$[-1, 1]$$; the condition image goes into ControlNet's own encoder, and the Diffusers convention is $$[0, 1]$$. Getting them backwards raises no error and simply learns poorly.
> 2. **Randomly replace some captions with the empty string during training.** The paper uses 50% (the official script's option is `--proportion_empty_prompts`). This forces ControlNet to understand the content of the picture from the condition image alone, makes it more robust at inference time when the prompt is incomplete or inaccurate, and makes guess mode possible.
> 3. **"Sudden convergence".** The paper observes that the model does not learn to follow the condition image gradually: at some step (usually before 10K steps) it suddenly starts obeying the condition image, and before that the generated images look unrelated to it ([Section 6.1](#61-sudden-convergence) reproduces this phenomenon on a small model). So do not rush to tune hyperparameters when you see no effect early in training; instead, periodically generate images with fixed validation condition images and seeds and watch them.
> 4. **Keep the learning rate small.** The copy starts from good weights; the paper and the official script use about $$10^{-5}$$, and a larger value quickly destroys the inherited features.
> 5. **GPU memory.** ControlNet has 360M trainable parameters, and AdamW stores two extra states for every parameter. If memory is short, consider in this order: gradient checkpointing, gradient accumulation (see [the large-scale training post, Section 3.3](/deep-learning/en/large-scale-training/#sec-3.3)), mixed precision (see [the large-scale training post, Section 3.2](/deep-learning/en/large-scale-training/#sec-3.2)), 8-bit Adam, and a smaller batch.

## 10. Different condition images

ControlNet's structure and training objective are the same for every condition, and each condition trains its own set of ControlNet weights. The only difference is **how the condition image is obtained and preprocessed**:

| Condition | How to get it | Channels | Preprocessing notes | What it constrains |
|---|---|---|---|---|
| Canny edges | Canny operator | 1 (often copied to 3) | The thresholds decide how much detail there is; the threshold style at inference should be close to training | Outlines, local edges |
| Depth | Monocular depth estimation (e.g. MiDaS) or a sensor | 1 | The normalization (per-image min-max, near is bright or far is bright) must match training | Front-to-back order, overall geometry |
| Human pose | Keypoint detection (e.g. OpenPose), drawn as a skeleton image | 3 | The skeleton's color coding is the identity of each joint and must not be changed | Pose of people |
| Segmentation map | Semantic segmentation (e.g. ADE20K classes) | 3 (color-coded) or K (one-hot) | Resize only with nearest neighbor; bilinear creates classes that do not exist | What each region is |
| Scribble / line art | Drawn by the user, or from HED or a line-art extractor | 1 | During training, augment lines with random thickening, breaks, etc., to cope with irregular hand drawing | Rough shape |
| Normal map | Normal estimation | 3 | The coordinate convention (which channel points where) must be consistent | Surface orientation, local geometry |

```python
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def canny_condition(image_uint8, low=100, high=200):
    """[H, W, 3] uint8 → [1, 3, H, W] float, range [0, 1]"""
    edges = cv2.Canny(image_uint8, low, high)                       # [H, W], 0 or 255
    edges = torch.from_numpy(edges).float() / 255.0
    return edges[None, None].repeat(1, 3, 1, 1)


def depth_condition(depth):
    """[B, 1, H, W] depth at any scale → normalized per image to [0, 1]"""
    d_min = depth.amin(dim=(2, 3), keepdim=True)
    d_max = depth.amax(dim=(2, 3), keepdim=True)
    return (depth - d_min) / (d_max - d_min + 1e-6)


def segmentation_condition(labels, num_classes, size):
    """[B, H, W] class indices → [B, K, h, w] one-hot; resizing must use nearest neighbor"""
    labels = F.interpolate(labels[:, None].float(), size=size, mode="nearest")[:, 0].long()
    return F.one_hot(labels, num_classes).permute(0, 3, 1, 2).float()
```

> **Pitfalls**
>
> 1. **Use the same preprocessor for training and inference.** If a ControlNet was trained with MiDaS depth and you switch to a different depth estimator at inference time, the scale and detail style of the depth differ, and the quality drops noticeably.
> 2. **Errors in the condition image are passed straight to the result.** If pose detection gets a wrist wrong, the generated hand will be wrong; ControlNet faithfully obeys a wrong condition image.
> 3. **The condition image resolution should match the output** (512×512 for SD 1.5, i.e. 8 times the latent). The pipeline resizes automatically, but pay attention to how it is resized (especially for segmentation maps).

## 11. Related methods

| Method | Condition | How it is injected | Characteristics |
|---|---|---|---|
| ControlNet | Spatial condition image | Copy the first half of the U-Net, 13 zero-convolution residuals | The strongest control; the largest parameter and inference cost (+42% parameters, an extra half U-Net per step) |
| T2I-Adapter | Spatial condition image | A small convolutional network produces multi-scale features that are added to the U-Net encoder | About 77M parameters; the features do not depend on the timestep, so they are computed only once for the whole sampling chain |
| ControlNet-XS, ControlLoRA | Spatial condition image | A smaller control branch, or LoRA on the copy | Approach ControlNet's quality with far fewer parameters |
| IP-Adapter | Reference image (style, identity) | Adds a new set of cross-attention layers that read image features, in parallel with the text cross-attention | Governs "what it looks like", not pixel-aligned structure; can be used together with ControlNet |
| Uni-ControlNet, ControlNet-Union | Multiple conditions | One network that accepts several conditions at once | Avoids "one model per condition" |

## 12. Summary

| Step | What is done | Key points |
|---|---|---|
| Structure | Freeze the original U-Net; copy the encoder and middle block as a trainable copy; the copy's outputs go through zero convolutions and are added to the skips and the middle block | SD 1.5: 12 skips + 1 middle block, 13 zero convolutions |
| Condition input | A small convolutional network reduces the condition image to latent resolution and adds it to the copy's input through a zero convolution | The condition image does not go into the VAE, range $$[0, 1]$$ |
| Initialization | The zero convolutions' weights and biases are all 0 | Step 0 is bit-for-bit the same as the original model; zero weights still get gradients |
| Training | The noise MSE is unchanged and only ControlNet is trained; drop the prompt 50% of the time | "Sudden convergence" appears |
| Inference | The sampler is unchanged; control scale scales the residuals and CFG governs the text | Multiple ControlNets can be stacked, and control can be applied for only some timesteps |
| Cost | About 361M parameters on SD 1.5 (42% of the U-Net), and an extra half U-Net per step | Lighter alternatives: T2I-Adapter, ControlNet-XS |
| Experiments in this post | A Canny ControlNet on FashionMNIST | Takes off suddenly at about step 300; zero initialization takes off more than twice as early as random initialization; as the scale goes from 0 to 2, edge F1 (8 images) goes from 0.68 to 0.97 |

## 13. Self-check

1. Why not fine-tune the whole diffusion model directly, or concatenate the condition image to the input?
2. Why does ControlNet copy the original U-Net's encoder instead of creating a randomly initialized network?
3. The output of a zero convolution is 0 at first, so why can it still learn? What is $$W$$ after the one SGD step in the hand calculation of [Section 4.4](#44-why-all-zero-weights-can-still-learn)?
4. At the first training step, can the copy before the zero convolutions get a gradient? Why?
5. What is "sudden convergence"? If the samples do not change in the first few hundred steps of training, does that mean the code has a problem?
6. In this post's experiment, what was different when the output zero convolutions were replaced by random initialization? Why might the effect be larger on a large model such as SD?
7. What do control scale and the CFG guidance scale each control?
8. Why drop the text (or class) condition with 50% probability during training?
9. What goes wrong if you freeze the U-Net first and then `deepcopy` it?
10. What kinds of conditions are ControlNet, T2I-Adapter (see [the T2I-Adapter post, Section 4](/deep-learning/en/t2i-adapter/#4-architecture-and-equations)) and IP-Adapter (see [the IP-Adapter post, Section 4](/deep-learning/en/ip-adapter/#4-architecture-and-equations)) each suited to?

<details markdown="1">
<summary>Answers</summary>

1. Direct fine-tuning needs a lot of paired data, easily overfits on small data and destroys the generation ability learned in pretraining, and every condition requires storing a whole copy of the model. Concatenating to the input changes the structure of the first layer, and the newly added channels start from random initialization, which also disturbs the original model. ControlNet freezes the original model and learns only an increment that starts from 0.
2. The copy starts from the original model's weights and already knows how to extract useful multi-scale features from noisy images; it only has to learn "how to combine them with the condition image". A newly created network would have to learn all of that from scratch, which is much slower and also less stable on small data.
3. The gradient of the weight is the output gradient times the input and does not depend on the weight itself, so as long as the input is not 0 there is a gradient. $$W = (-0.05, -0.1)$$.
4. No. The gradient has to be multiplied by the zero convolution's weight to go backward, and at the first step that weight is 0. Only after the zero convolution is updated to non-zero does the copy start to get gradients.
5. During training the samples are barely affected by the condition image for a long time, and then within a very short number of steps they suddenly learn to generate according to the condition. No change in the first few hundred steps is the normal behavior of zero initialization and does not mean the code is wrong; to judge the code, check whether the initial output equals the original model and whether the zero convolutions have non-zero gradients.
6. With random initialization the output at step 0 is already perturbed by random residuals, and the takeoff comes more than twice as late, though it catches up later. On a large model, 13 random residuals are added into every skip at the same time, so the initial perturbation is much larger and may directly destroy generation quality, and training has to "repair" this damage first.
7. Control scale multiplies the control residuals and decides how strongly the condition image acts; CFG combines the predictions with and without text and decides how strongly the text acts. The two are independent.
8. It forces ControlNet to recognize what to draw from the condition image alone, without relying on the text; this way, control still works at inference time when the prompt is simple or even empty (guess mode).
9. `deepcopy` copies `requires_grad=False` along with the weights, so the copy is frozen as well and ControlNet learns nothing. You should copy first and freeze the original model afterwards.
10. ControlNet: pixel-aligned spatial conditions (edges, depth, pose, segmentation), with the strongest control and the highest cost. T2I-Adapter: also spatial conditions but lighter, suited to cases where control precision matters less or where several conditions are stacked. IP-Adapter: "what it looks like" information such as the style or identity of a reference image, without pixel alignment.

</details>

## 14. Key takeaways

- **What problem does ControlNet solve?** It adds pixel-aligned spatial conditions (edges, depth, pose, segmentation, etc.) without damaging the pretrained diffusion model. Text decides what to draw, and the condition image decides how to arrange it.
- **What is the structure?** Freeze the original U-Net; copy its encoder and middle block as a trainable copy that also receives the condition image; the copy's output at each resolution goes through a zero convolution and is added as a residual to the original U-Net's skip connections and middle block output. The final noise prediction is still produced by the frozen decoder.
- **Why zero initialization?** It guarantees that at training step 0 the model is bit-for-bit the same as the original, so training starts from a good point and is not disrupted by random residuals. All-zero weights can still learn: $$\partial\mathcal{L}/\partial W = (\partial\mathcal{L}/\partial y)\,x^\top$$ does not depend on $$W$$; but at the first step the parameters before the zero convolutions get a zero gradient, and the gradient spreads forward gradually.
- **Why copy instead of creating a new network?** The copy starts from the original model's weights and already extracts useful visual features, so it only has to learn "how to combine them with the condition image", which is much faster than training from scratch and more stable on small data.
- **What changes in training and sampling?** The training objective is still the noise MSE, and only ControlNet is trained; the sampler is completely unchanged, and the noise prediction just takes one extra condition-image input. 50% of captions are dropped, and "sudden convergence" appears during training.
- **How large is it on SD 1.5?** The condition encoder reduces a 512×512 condition image to 64×64; 12 skips + 1 middle block give 13 residuals in total; about 361M parameters, 42% of the U-Net.
- **How do control scale and CFG differ?** The former scales the control residuals and governs the strength of the condition image; the latter combines the two predictions with and without the text condition and governs the strength of the text. Guess mode adds residuals only to the conditional branch and weights them by resolution.
- **Common pitfalls?** Freezing first and then `deepcopy` freezes the copy too; the frozen U-Net's forward pass must not be put inside `no_grad`; `model.train()` also switches the frozen part into training mode; the condition image does not go into the VAE and its range is $$[0, 1]$$; the number, channels and resolution of the residuals must match the base's skips one to one.
