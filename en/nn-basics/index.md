---
date: 2026-11-28 11:18:00 -0800
tags: [Neural Networks]
keywords: >-
  neural network basics, NumPy from scratch, MLP, activation functions, ReLU, GELU, SiLU, GLU, softmax, cross entropy, BCE, one-hot, label smoothing, backpropagation, autograd, micrograd, gradient check, initialization, Xavier, Kaiming, SGD, momentum, Adam, AdamW, warmup, cosine schedule, EMA, overfitting, regularization, L2 regularization, L1 regularization, dropout, weight decay, convolution, im2col, pooling, receptive field, transposed convolution, checkerboard artifacts, ResNet, residual connection, BatchNorm, LayerNorm, GroupNorm, RMSNorm, adaptive normalization, AutoEncoder, PCA, U-Net, embedding, RNN, PyTorch training loop.
summary: >-
  A beginner-friendly tour of the neural network basics used in the Transformer and diffusion posts: MLPs and activations, softmax and cross-entropy, backpropagation and a minimal autograd, initialization, optimizers and schedules, EMA, regularization, convolutions, residual connections, normalization, autoencoders and U-Net, embeddings and RNNs, and a full training loop. Classic units come with NumPy-from-scratch code checked against PyTorch.
layout: note
lang: en
title: "Neural network basics: from MLPs to U-Net"
description: "Neural network basics for ML beginners, used throughout the blog: MLPs, activations, losses, backprop and a minimal autograd, initialization, optimizers and schedules, overfitting and regularization, convolutions and transposed convolutions, residual connections, normalization layers, autoencoders, U-Net, embeddings and RNNs, with NumPy-from-scratch implementations next to the PyTorch versions, runnable checks and small experiments."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# Neural network basics: from MLPs to U-Net

This post is for readers who are new to machine learning. It collects the neural network knowledge that the other posts assume you already have. Each section first explains what a concept is, then gives the formula and explains every symbol in it, and finally gives code. For classic small units such as softmax, cross-entropy, backpropagation, optimizers, convolution and the training loop, a single code block gives both a **NumPy from-scratch implementation** and the **PyTorch version**, and checks that the two agree numerically. For parts that are long to write in NumPy and not very instructive, such as normalization and U-Net, only the PyTorch version is given. The math used here (expectation, variance, KL, maximum likelihood and so on) is in [the math foundations post](/deep-learning/en/math-foundation/).

## References

This post mainly follows Chapters 6–9 of the textbook by Goodfellow et al. [1] and *Dive into Deep Learning* [2]; for each specific method, we follow the original paper. Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] Textbook**: Goodfellow, Bengio, Courville. *Deep Learning*, Chapter 6–9. MIT Press, 2016. [deeplearningbook.org](https://www.deeplearningbook.org/). A systematic treatment of feedforward networks, regularization, optimization and convolutional networks.
- <a id="ref-2"></a>**[2] A textbook with code**: Zhang, Lipton, Li, Smola. *Dive into Deep Learning*. [zh.d2l.ai](https://zh.d2l.ai/). Every concept comes with a PyTorch implementation; the Chinese edition is complete.
- <a id="ref-3"></a>**[3] Initialization**: Glorot, Bengio. *Understanding the difficulty of training deep feedforward neural networks*. AISTATS 2010; He, Zhang, Ren, Sun. *Delving Deep into Rectifiers*. ICCV 2015. [arxiv.org/abs/1502.01852](https://arxiv.org/abs/1502.01852). The sources of Xavier and Kaiming initialization.
- <a id="ref-4"></a>**[4] Optimizers**: Kingma, Ba. *Adam: A Method for Stochastic Optimization*. ICLR 2015. [arxiv.org/abs/1412.6980](https://arxiv.org/abs/1412.6980); Loshchilov, Hutter. *Decoupled Weight Decay Regularization*. ICLR 2019. [arxiv.org/abs/1711.05101](https://arxiv.org/abs/1711.05101). Adam and AdamW.
- <a id="ref-5"></a>**[5] Dropout**: Srivastava et al. *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR 2014.
- <a id="ref-6"></a>**[6] Convolution arithmetic**: Dumoulin, Visin. *A guide to convolution arithmetic for deep learning*. 2016. [arxiv.org/abs/1603.07285](https://arxiv.org/abs/1603.07285); for animations see [vdumoulin/conv_arithmetic](https://github.com/vdumoulin/conv_arithmetic). It has animations for the many stride / padding combinations of convolution and transposed convolution, and is highly recommended.
- <a id="ref-7"></a>**[7] Checkerboard artifacts**: Odena, Dumoulin, Olah. *Deconvolution and Checkerboard Artifacts*. Distill, 2016. [distill.pub/2016/deconv-checkerboard](https://distill.pub/2016/deconv-checkerboard/). You can interactively change the kernel and stride and watch the artifacts.
- <a id="ref-8"></a>**[8] Residual networks**: He, Zhang, Ren, Sun. *Deep Residual Learning for Image Recognition*. CVPR 2016. [arxiv.org/abs/1512.03385](https://arxiv.org/abs/1512.03385).
- <a id="ref-9"></a>**[9] Normalization**: Ioffe, Szegedy. *Batch Normalization*. ICML 2015. [arxiv.org/abs/1502.03167](https://arxiv.org/abs/1502.03167); Ba, Kiros, Hinton. *Layer Normalization*. 2016. [arxiv.org/abs/1607.06450](https://arxiv.org/abs/1607.06450); Wu, He. *Group Normalization*. ECCV 2018. [arxiv.org/abs/1803.08494](https://arxiv.org/abs/1803.08494); Zhang, Sennrich. *Root Mean Square Layer Normalization*. NeurIPS 2019. [arxiv.org/abs/1910.07467](https://arxiv.org/abs/1910.07467).
- <a id="ref-10"></a>**[10] Activation functions**: Hendrycks, Gimpel. *Gaussian Error Linear Units (GELUs)*. 2016. [arxiv.org/abs/1606.08415](https://arxiv.org/abs/1606.08415); Shazeer. *GLU Variants Improve Transformer*. 2020. [arxiv.org/abs/2002.05202](https://arxiv.org/abs/2002.05202).
- <a id="ref-11"></a>**[11] U-Net**: Ronneberger, Fischer, Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015. [arxiv.org/abs/1505.04597](https://arxiv.org/abs/1505.04597).
- <a id="ref-12"></a>**[12] Course notes**: Stanford CS231n. [cs231n.github.io](https://cs231n.github.io/). Lecture notes on backpropagation, convolutional networks and training tips, with clear examples; the spiral dataset in Section 14 also comes from here.
- <a id="ref-13"></a>**[13] A minimal autograd**: Karpathy. *micrograd*. [github.com/karpathy/micrograd](https://github.com/karpathy/micrograd). A scalar automatic differentiation engine of about a hundred lines; the implementation in Section 5.4 follows it.

## 0. Roadmap

| Section | Content | Key points | Used mainly in |
|---|---|---|---|
| [3. MLPs and activation functions](#3-mlps-and-activation-functions) | Linear layers, ReLU / GELU / SiLU, gated GLU | Without nonlinearity, many layers equal one layer | The feed-forward network in the Transformer, GEGLU in SD, SiLU in DiT |
| [4. Output layers and losses](#4-output-layers-and-loss-functions) | softmax, cross-entropy, BCE, one-hot | Loss functions take logits | Classification, the contrastive loss in [the ViT and CLIP post](/deep-learning/en/vit-clip/), the GAN discriminator |
| [5. Backpropagation](#5-backpropagation-and-autograd) | Computation graph, hand-written gradients, gradient check, a minimal autograd | The chain rule; gradients accumulate by default | Understanding all training code |
| [6. Initialization](#6-parameter-initialization) | Xavier / Kaiming, zero initialization | Preserve the variance across layers; zero the last layer of a new branch | adaLN-Zero in [the DiT post](/deep-learning/en/dit/), zero convolution in [the ControlNet post](/deep-learning/controlnet/), B = 0 in [the LoRA post](/deep-learning/lora/) |
| [7. Optimizers and learning rates](#7-optimizers-and-learning-rates) | SGD, Adam, AdamW, warmup + cosine, EMA | AdamW decouples weight decay | All training; diffusion models sample with EMA weights |
| [8. Regularization](#8-regularization-and-train--eval-modes) | Overfitting, L2 / L1 regularization, dropout, train / eval modes | Choose the regularization strength on the validation set | Condition dropout in CFG, all inference code |
| [9. Convolution](#9-convolutional-neural-networks) | Size formula, receptive field, transposed convolution | Transposed convolution is not an inverse; watch for checkerboards | the U-Nets in [the VAE post](/deep-learning/en/generative-models-1-vae/), [the GAN post](/deep-learning/en/generative-models-2-gan/) and [the DDPM post](/deep-learning/en/ddpm-from-scratch/) |
| [10. Residual connections](#10-residual-connections) | ResBlock, why deep networks can be trained | Gradients have an identity path | All U-Nets and Transformers |
| [11. Normalization](#11-normalization) | BN / LN / GN / RMSNorm, conditional normalization | The only difference is which dimensions the statistics are computed over | GroupNorm in U-Net, LayerNorm in the Transformer, adaLN in DiT |
| [12. Encoder-decoder structures](#12-encoder-decoder-structures) | AutoEncoder, U-Net | Skip connections preserve high-resolution detail | [the VAE post](/deep-learning/en/generative-models-1-vae/), [the LDM post](/deep-learning/en/latent-diffusion/), the backbone of diffusion models |
| [13. Sequences and embeddings](#13-sequences-and-embeddings) | Embedding, RNN | A lookup = a one-hot times a matrix | [the Transformer post](/deep-learning/en/transformer-study/) |
| [14. The training loop](#14-a-complete-training-loop) | Minimal NumPy and PyTorch training loops side by side, a complete training-script skeleton, and finally code checks | Forward, backward, update, zero the gradients | All experiment code |
| [15](#15-summary)–[17](#17-key-takeaways) | Summary, self-check, key takeaways | | |

### Prerequisites

- **Python and NumPy**: matrix multiplication `@`, broadcasting (arrays of different shapes are automatically expanded by rules before an elementwise operation), and summing or taking the maximum along an axis (`sum(axis=...)`, `max(axis=...)`). PyTorch tensors are used almost exactly like NumPy arrays; the differences are that they can run on a GPU and can compute gradients automatically. The code in this post puts the two side by side.
- **Derivatives and the chain rule**: it is enough to know that a derivative says "how much the output changes when the input changes a little".
- The probability and information theory used here (expectation, variance, KL, maximum likelihood and so on) is in [the math foundations post](/deep-learning/en/math-foundation/).

## 1. Background

This chapter fixes the basic concepts used again and again later; readers who know them can go straight on.

### 1.1 Basic concepts

The following words appear again and again, so we explain them first.

- **Model and parameters.** A neural network is a function with parameters, $$f_\theta(x)$$: it takes an input $$x$$ (an image, a piece of text, a set of features) and outputs a prediction (class probabilities, a number, and so on). $$\theta$$ is the collective name for all the adjustable numbers in the network (weights and biases), called the **parameters**.
- **Training and the loss function.** The **loss function** $$\mathcal{L}$$ uses one number to measure how far the prediction is from the true answer (the **label**); smaller is better. **Training** means repeatedly adjusting $$\theta$$ on a batch of labeled data to make the loss smaller.
- **Gradient.** The **gradient** $$\partial\mathcal{L}/\partial\theta$$ of the loss with respect to the parameters is the vector (or an array with the same shape as the parameters) made of the partial derivatives of the loss with respect to each parameter. It says "how the loss changes if each parameter increases a little". The gradient points in the direction in which the loss grows fastest.
- **Gradient descent.** Moving the parameters a small step along the negative gradient decreases the loss; doing this repeatedly is **gradient descent**. How far each step goes is controlled by the **learning rate** ([Section 7](#7-optimizers-and-learning-rates)).
- **Batch, mini-batch and epoch.** A group of samples fed into the network at once is a **batch**, and the number of samples is the batch size. Using only a small randomly drawn batch of data (a **mini-batch**) to estimate the gradient at each step is stochastic gradient descent (SGD). One complete pass over the whole training set is an **epoch**.
- **Hyperparameters.** Quantities such as the learning rate, batch size, number of layers and width, which are set by a person beforehand and not learned by gradient descent, are called **hyperparameters**.
- **Training, validation and test sets.** Data is usually split into three parts: the **training set** is used to update the parameters; the **validation set** does not take part in training and is used to choose hyperparameters and to decide when to stop training; the **test set** is used only once at the end, to report how the model performs on new data.
- **Generalization and overfitting.** A model that does well on data it has not seen generalizes well. A model that does well on the training set but clearly worse on new data is **overfitting**; the methods that prevent overfitting are collectively called **regularization**, covered in [Section 8](#8-regularization-and-train--eval-modes).

Every step of training is the same loop: the forward pass computes the prediction and the loss, the backward pass computes the gradient, and the gradient is then used to update the parameters.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 170" role="img" aria-label="One training step: forward, loss, backward, update">
  <defs><marker id="nb-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="20" y="30" width="130" height="60" rx="10" fill="#f8f9fa" stroke="#98a2b3"/>
  <text x="85" y="56" text-anchor="middle">A batch</text><text x="85" y="76" text-anchor="middle" class="sm">inputs x, labels y</text>
  <rect x="200" y="30" width="150" height="60" rx="10" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="275" y="56" text-anchor="middle">Forward: network f_θ</text><text x="275" y="76" text-anchor="middle" class="sm">prediction ŷ = f_θ(x)</text>
  <rect x="400" y="30" width="150" height="60" rx="10" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="475" y="56" text-anchor="middle">Loss L(ŷ, y)</text><text x="475" y="76" text-anchor="middle" class="sm">a scalar; lower is better</text>
  <rect x="600" y="30" width="140" height="60" rx="10" fill="#fff4ec" stroke="#e0662b"/>
  <text x="670" y="56" text-anchor="middle">Backward</text><text x="670" y="76" text-anchor="middle" class="sm">gradient ∂L/∂θ</text>
  <rect x="300" y="115" width="200" height="44" rx="10" fill="#fff4ec" stroke="#e0662b"/>
  <text x="400" y="142" text-anchor="middle">Update: θ ← θ − η · ∂L/∂θ</text>
  <line x1="150" y1="60" x2="198" y2="60" stroke="#475467" marker-end="url(#nb-ar)"/>
  <line x1="350" y1="60" x2="398" y2="60" stroke="#475467" marker-end="url(#nb-ar)"/>
  <line x1="550" y1="60" x2="598" y2="60" stroke="#475467" marker-end="url(#nb-ar)"/>
  <path d="M670,90 L670,137 L502,137" fill="none" stroke="#475467" marker-end="url(#nb-ar)"/>
  <path d="M300,137 L275,137 L275,92" fill="none" stroke="#475467" marker-end="url(#nb-ar)"/>
</svg>
<figcaption>The loop of one training step. Blue is the forward pass; orange is the backward pass and the update; the updated parameters are used for the next batch. Section 5 covers the backward pass, Section 7 covers the update, and Section 14 assembles them into a complete training loop.</figcaption>
</figure>

This is a reference post, so there is no need to read it from start to end: look up the part you need by following the roadmap in [Section 0](#0-roadmap). The chapters that follow cover MLPs and activation functions, loss functions, backpropagation, initialization, optimizers, regularization, convolution, residual connections, normalization, encoder-decoder structures, sequences and embeddings, and finally the training loop; the hand-computed gradient descent step and the minimal runnable example are at the end of [Section 5.1](#51-the-computation-graph-and-the-chain-rule).

## 2. Notation

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$B$$ | Batch size | `B`, `x.shape[0]` | Scalar |
| $$x$$ | Input, one sample per row. $$\mathbb{R}^{B \times d_{\text{in}}}$$ denotes a real matrix with $$B$$ rows and $$d_{\text{in}}$$ columns | `x` | `(B, d_in)` |
| $$d_{\text{in}}, d_{\text{out}}, d_{\text{hid}}$$ | Widths of the input, output and hidden layer | `d_in`, `d_out`, `H` | Scalar |
| $$W, b$$ | Weights, bias | `layer.weight`, `layer.bias` | `nn.Linear`: `(d_out, d_in)`, `(d_out,)` |
| $$\theta$$ | Collective name for all model parameters | `model.parameters()` | |
| $$C, H, W$$ | Number of channels, height and width of an image | `x.shape` | `(B, C, H, W)` |
| $$K$$ | Number of classes | `K` | Scalar |
| $$z$$ | The logits of one sample or of a batch (Sections 4 and 5) | `z` | `(B, K)` |
| $$\eta$$ | Learning rate | `lr` | Scalar |
| $$\mathcal{L}$$ | Loss | `loss` | Scalar |
| $$\partial\mathcal{L}/\partial\theta$$ | Gradient of the loss with respect to the parameters | `param.grad` | Same as $$\theta$$ |
| $$A^\top$$ | Transpose of the matrix $$A$$ (swap rows and columns) | `A.T` | |
| $$a \odot b$$ | Elementwise product (corresponding entries of two arrays of the same shape are multiplied) | `a * b` | Same as `a` |
| $$\mathbb{1}[\cdot]$$ | Indicator function: 1 if the condition in the brackets holds, 0 otherwise | `(cond).astype(float)` | |
| $$\lVert v\rVert$$ | L2 norm (length) of a vector: $$\sqrt{\sum_i v_i^2}$$; $$\lVert v\rVert^2$$ is the sum of the squares of its components | `np.linalg.norm(v)` | Scalar |
| $$\leftarrow$$ | Assignment: update the variable on the left with the value computed on the right | `=` | |

In the formulas, $$W$$ always denotes weights; the image width appears only in the shape `(B, C, H, W)`. In the text, "Eq. (n)" refers to the n-th numbered equation in this post; click it to jump there.

Conventions for the code blocks: a code block with a NumPy implementation is divided into three parts, "NumPy", "PyTorch" and "Comparison". The code block in Section 3.1 imports `numpy as np`, `torch`, `torch.nn as nn` and `torch.nn.functional as F`, and later code blocks reuse these names and the functions defined earlier (such as `softmax` and `relu`); pasting them into one notebook in order is enough to run them. A few letters mean different things in different subsections, and are explained again when they appear: $$m$$ is the momentum in Section 7.1 and the dropout mask in Section 8.3; $$s$$ is the standard deviation of the weights in Section 6.1 and the convolution stride in Section 9; $$p$$ is the drop probability in Section 8.3 and the padding in Section 9; $$z$$ is the logits in Sections 4 and 5 and the code of the AutoEncoder in Section 12.1.

## 3. MLPs and activation functions

This section introduces the most basic network structure, the **multilayer perceptron** (MLP). It is made of linear layers and activation functions stacked alternately, and it appears in the feed-forward layers of the Transformer (see [the Transformer post, Section 3.1](/deep-learning/en/transformer-study/#31-the-transformer-flow-chart)) and in the time-embedding network of diffusion models.

### 3.1 Linear layers

The **linear layer** (also called a fully connected layer) is the most basic building block of neural networks: each output is a weighted sum of all the inputs plus a bias, which amounts to an affine transformation of the input vector. It has $$d_{\text{out}}$$ outputs, and each output has its own set of $$d_{\text{in}}$$ weights and one bias. These weights and biases are the parameters to be learned in training.

In PyTorch, `nn.Linear(d_in, d_out)` computes, for a batch of inputs (one sample per row),

<span id="eq-1"></span>

$$
y = xW^\top + b, \qquad x \in \mathbb{R}^{B \times d_{\text{in}}},\ W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}},\ b \in \mathbb{R}^{d_{\text{out}}}. \tag{1}
$$

Here $$d_{\text{in}}$$ and $$d_{\text{out}}$$ are the lengths of the input and output vectors; each row of $$x$$ is one sample; row $$o$$ of $$W$$ is the set of weights of output $$o$$; $$b$$ is the bias vector, which is automatically added to every row (broadcasting); the output is $$y \in \mathbb{R}^{B \times d_{\text{out}}}$$, and the entry in row $$i$$ and column $$o$$ is $$y_{io} = \sum_{j} x_{ij}W_{oj} + b_o$$, that is, output $$o$$ of sample $$i$$.

Note that PyTorch stores the weights with shape `(d_out, d_in)`, which is why the formula has a transpose. The number of parameters is $$d_{\text{in}} d_{\text{out}} + d_{\text{out}}$$. A linear layer acts on the last dimension of the input, and all the leading dimensions are treated as batch dimensions: a token sequence of shape `(B, N, d)` can be fed directly into `nn.Linear(d, d')` to give `(B, N, d')`, and this is how all the projections in a Transformer are used.

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

# ---------- NumPy ----------
# x: (..., d_in), W: (d_out, d_in), b: (d_out,)
def linear(x, W, b):
    return x @ W.T + b                # Eq. (1); leading dimensions are batch dimensions

# ---------- PyTorch ----------
lin = nn.Linear(4, 3)
# (B, N, d_in): a batch of token sequences
x = torch.randn(2, 5, 4)
print(lin.weight.shape)               # torch.Size([3, 4]): (d_out, d_in)

# ---------- Comparison ----------
W, b = lin.weight.detach().numpy(), lin.bias.detach().numpy()
# Output: ~1e-7 (float32 rounding)
print(np.abs(linear(x.numpy(), W, b) - lin(x).detach().numpy()).max())
```

### 3.2 Why we need nonlinearity

Two linear layers stacked together are still linear: $$(xW_1)W_2 = x(W_1W_2)$$, and any number of layers is equivalent to one. Only when a nonlinear **activation function** $$\sigma$$ is inserted between the linear layers can the network represent complex functions. A two-layer MLP is written as

<span id="eq-2"></span>

$$
\operatorname{MLP}(x) = \sigma(xW_1^\top + b_1)\,W_2^\top + b_2. \tag{2}
$$

Here the first linear layer, $$W_1 \in \mathbb{R}^{d_{\text{hid}} \times d_{\text{in}}}$$ and $$b_1 \in \mathbb{R}^{d_{\text{hid}}}$$, maps the input to $$d_{\text{hid}}$$ dimensions; $$d_{\text{hid}}$$ is called the **hidden width**, and the intermediate result $$\sigma(xW_1^\top + b_1)$$ is called the **hidden layer** (it is neither the input nor the output); $$\sigma$$ is the activation function, applied elementwise; the second linear layer, $$W_2 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{hid}}}$$ and $$b_2 \in \mathbb{R}^{d_{\text{out}}}$$, then maps to the output dimension.

As long as the hidden layer is wide enough, such a two-layer network can approximate any continuous function to arbitrary accuracy (the universal approximation theorem). In practice "deeper" is more common than "wider", because a deep network can represent equally complex functions with fewer parameters.

```python
# ---------- NumPy ----------
def relu(z):
    return np.maximum(0, z)

def mlp(x, W1, b1, W2, b2):           # Eq. (2), with σ = ReLU
    return linear(relu(linear(x, W1, b1)), W2, b2)

# ---------- PyTorch ----------
net = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))
x = torch.randn(5, 4)

# ---------- Comparison: take out the PyTorch parameters and recompute with NumPy ----------
W1, b1, W2, b2 = [p.detach().numpy() for p in net.parameters()]
# Output: ~1e-7
print(np.abs(mlp(x.numpy(), W1, b1, W2, b2) - net(x).detach().numpy()).max())
```

### 3.3 Common activation functions

An **activation function** is a nonlinear function applied elementwise, placed after a linear layer. Early networks often used sigmoid and tanh; today CNNs default to ReLU, and Transformers and diffusion models mostly use the smoother GELU and SiLU. In the table below, $$z$$ is the input of the activation function (a real number, usually one output of a linear layer) and $$e \approx 2.718$$ is the natural constant. **Saturation** in the table means that when the absolute value of the input is large, the function is almost flat, its derivative is close to 0, and gradients cannot pass through ([Section 5.3](#53-vanishing-and-exploding-gradients)):

| Activation | Formula | Properties | Used in |
|---|---|---|---|
| sigmoid | $$\frac{1}{1 + e^{-z}}$$ | Output in (0, 1); saturates at both ends, gradient near 0 | Binary classification outputs, gates |
| tanh | $$\frac{e^z - e^{-z}}{e^z + e^{-z}}$$ | Output in (−1, 1), centered at 0; also saturates | RNNs, limiting outputs to [−1, 1] |
| ReLU | $$\max(0, z)$$ | Simple to compute; gradient is exactly 1 on the positive side and 0 on the negative side ("dead neurons") | The default choice for CNNs |
| GELU | $$z\,\Phi(z)$$, where $$\Phi(z)$$ is the cumulative distribution function (CDF) of the standard normal distribution, that is, the probability that a standard normal variable is less than $$z$$ | A smooth version of ReLU [[10]](#ref-10) | BERT, GPT, ViT |
| SiLU / Swish | $$z \cdot \operatorname{sigmoid}(z)$$ | Smooth, nonmonotonic | The U-Net and DiT of diffusion models |

<figure>
<img src="/deep-learning/assets/nn-basics/activations.png" alt="Curves of five activation functions">
<figcaption>Five activation functions. GELU and SiLU are close to ReLU on the positive side, are smooth near 0, and have a small negative dip on the negative side.</figcaption>
</figure>

The **gated linear unit** (GLU) is a variant of the activation function: it splits the output of the first linear layer of the feed-forward block into two halves, passes one half through an activation and multiplies it elementwise onto the other half, like a "valve" that controls how much of each component passes through:

<span id="eq-3"></span>

$$
\operatorname{GLU}(x) = (xW_a) \odot \sigma(xW_b). \tag{3}
$$

Here $$x$$ is the input of this layer (one token or sample per row); $$W_a$$ and $$W_b$$ are two weight matrices of the same shape, each mapping $$x$$ to the hidden width (biases are omitted here); $$\sigma$$ is an activation function, and $$\sigma(xW_b)$$ is the "valve", where each component decides how much of the corresponding component of $$xW_a$$ passes; $$\odot$$ is the elementwise product.

With GELU as $$\sigma$$ we get **GEGLU** (the feed-forward network in [the Stable Diffusion post, Section 7.3](/deep-learning/en/stable-diffusion/#73-feed-forward-network-geglu-and-basictransformerblock)), and with SiLU we get **SwiGLU** (LLMs such as LLaMA; why it is used, how to choose the hidden width and a full implementation are in [the Llama post, Section 6](/deep-learning/gpt2-to-llama/#6-swiglu)) [[10]](#ref-10).

Below we write each activation function and SwiGLU in NumPy and compare them with the PyTorch built-ins. NumPy has no error function erf, so GELU uses the common tanh approximation, which differs from the exact $$z\,\Phi(z)$$ by at most about $$4 \times 10^{-4}$$; PyTorch selects this approximation with `F.gelu(x, approximate="tanh")`.

```python
# ---------- NumPy ----------
def sigmoid(z): return 1 / (1 + np.exp(-z))
# same as np.tanh
def tanh(z):    return (np.exp(z) - np.exp(-z)) / (np.exp(z) + np.exp(-z))
def silu(z):    return z * sigmoid(z)
# NumPy has no erf, so use the tanh approximation; the exact z·Φ(z) can use scipy.special.erf
def gelu(z):
    u = np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)
    return 0.5 * z * (1 + np.tanh(u))
def swiglu(x, Wa, Wb):                # Eq. (3), with σ = SiLU
    return (x @ Wa) * silu(x @ Wb)

# ---------- PyTorch ----------
z = np.linspace(-3, 3, 7, dtype=np.float32); zt = torch.from_numpy(z)
pairs = [(sigmoid, torch.sigmoid), (tanh, torch.tanh), (relu, F.relu),
         (silu, F.silu), (gelu, lambda t: F.gelu(t, approximate="tanh"))]
for f_np, f_pt in pairs:
    # Output: all on the order of 1e-7
    print(f_np.__name__, np.abs(f_np(z) - f_pt(zt).numpy()).max())
# Output: the exact and approximate versions differ by about 4e-4
print((F.gelu(zt) - F.gelu(zt, approximate="tanh")).abs().max())
x, Wa, Wb = torch.randn(5, 4), torch.randn(4, 8), torch.randn(4, 8)
ref = (x @ Wa) * F.silu(x @ Wb)
print(np.abs(swiglu(x.numpy(), Wa.numpy(), Wb.numpy()) - ref.numpy()).max())
```

## 4. Output layers and loss functions

The output of the last layer of a network has to be turned into the form the task needs (probabilities, numbers) and then compared with the true label to give the **loss function**; training means making the loss smaller. This section covers softmax and cross-entropy for classification, BCE for binary classification, and MSE and L1 for regression.

### 4.1 Logits and softmax

The last layer of a classification network outputs $$K$$ arbitrary real numbers (one per class), called **logits**. They can be positive or negative and do not sum to 1, so they are not yet probabilities. **Softmax** first takes the exponential to make them all positive, and then divides by the sum to normalize, giving a probability distribution:

<span id="eq-4"></span>

$$
\operatorname{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}. \tag{4}
$$

Here $$z = (z_1, \dots, z_K)$$ are the $$K$$ logits of one sample; $$k$$ is the index of the class being computed; $$j$$ in the denominator is the summation index running over all $$K$$ classes. The $$K$$ outputs are all between 0 and 1 and sum to 1, and the $$k$$-th is the probability the model assigns to "belongs to class $$k$$". The larger a logit, the larger the corresponding probability, and the exponential amplifies the differences.

Two practical details.

**Numerical stability.** $$e^{z}$$ overflows to `inf` when $$z$$ is large. Since softmax does not change when the same constant is added to all logits, the implementation first subtracts the maximum:

<span id="eq-5"></span>

$$
\operatorname{softmax}(z) = \operatorname{softmax}\big(z - \max_j z_j\big). \tag{5}
$$

$$\max_j z_j$$ is the largest of the $$K$$ logits. After subtracting it, the largest exponent is $$e^0 = 1$$, which cannot overflow; the numerator and denominator were both multiplied by $$e^{-\max_j z_j}$$, so the result is unchanged. `torch.softmax` and `log_softmax` both do this internally.

**Temperature.** In $$\operatorname{softmax}(z/\tau)$$, $$\tau > 0$$ is called the temperature: $$\tau < 1$$ magnifies the differences between logits and makes the distribution sharper; $$\tau > 1$$ shrinks the differences and makes it flatter. The learnable temperature of CLIP (see [the ViT and CLIP post, Section 4](/deep-learning/en/vit-clip/#4-clip)) and the temperature used when sampling from language models are both this $$\tau$$.

The NumPy implementation below also has a `log_softmax`: cross-entropy (Section 4.2) needs the logarithm of softmax, and computing softmax first and then taking the log gives $$\log 0 = -\infty$$ when a probability is very small. So we compute it directly as $$\log\operatorname{softmax}(z)_k = z_k - \log\sum_j e^{z_j}$$, where $$\log\sum_j e^{z_j}$$ is likewise computed after subtracting the maximum (this trick is called log-sum-exp).

```python
# ---------- NumPy ----------
def softmax(z, axis=-1, tau=1.0):
    z = z / tau                                       # temperature τ
    # Eq. (5): subtract the max first so exp cannot overflow
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)        # Eq. (4)

# log softmax = z - log Σ e^z (log-sum-exp)
def log_softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))

# ---------- PyTorch ----------
logits = np.array([[1000.0, 1001.0, 1002.0],
                   [1.0, 2.0, 3.0]], dtype=np.float32)
lt = torch.from_numpy(logits)
with np.errstate(over="ignore", invalid="ignore"):
    # Output [nan nan nan]: taking exp directly overflows to inf/inf
    print(np.exp(logits[0]) / np.exp(logits[0]).sum())
print(softmax(logits))   # both rows are [0.090 0.245 0.665]
print(np.abs(softmax(logits) - torch.softmax(lt, -1).numpy()).max())   # 0
# Output: 0
print(np.abs(log_softmax(logits) - torch.log_softmax(lt, -1).numpy()).max())
# Output: small τ is sharper, large τ is flatter
print(softmax(logits[1], tau=0.5), softmax(logits[1], tau=2.0))
```

### 4.2 Cross-entropy and one-hot

The true class $$y$$ is written as a **one-hot vector**: a vector of length $$K$$ whose entry $$y$$ is 1 and all others are 0. Classes are encoded as one-hot rather than as integers 1, 2, 3, … because integers have a size and distance relation (3 is "bigger" than 1), while classes do not.

The **cross-entropy loss** measures how far the predicted probability distribution is from the true label: it is the cross-entropy between the one-hot distribution and the predicted distribution, which simplifies to the negative log probability of the correct class:

<span id="eq-6"></span>

$$
\mathcal{L}_{\text{CE}} = -\sum_k \mathbb{1}[k = y]\,\log\operatorname{softmax}(z)_k = -\log\operatorname{softmax}(z)_y. \tag{6}
$$

Here $$z$$ is the logits of one sample and $$y$$ is its true class index; $$\mathbb{1}[k = y]$$ is the indicator function, equal to 1 when $$k = y$$ and 0 otherwise, which is exactly entry $$k$$ of the one-hot vector; $$\log$$ is the natural logarithm. Only the term with $$k = y$$ in the sum is nonzero, so it simplifies to the form on the far right. The loss of a batch is the average of the losses of its $$B$$ samples.

The closer the probability the model gives to the correct class is to 1, the closer the loss is to 0. It is also the negative log-likelihood under a categorical distribution assumption; see [the math foundations post, Section 7.1](/deep-learning/en/math-foundation/#71-entropy-and-cross-entropy) and [Section 8](/deep-learning/en/math-foundation/#8-maximum-likelihood-estimation).

PyTorch's `F.cross_entropy(logits, y)` **takes logits and integer labels** and does `log_softmax` internally; do not apply softmax yourself first and then pass the result in.

**Label smoothing** is a small modification of cross-entropy: it replaces the one-hot target with

<span id="eq-7"></span>

$$
\tilde y = (1 - \varepsilon)\cdot\text{onehot}(y) + \varepsilon/K, \tag{7}
$$

where $$\varepsilon$$ is a small hyperparameter (commonly 0.1), $$\tilde y$$ is the smoothed target distribution (a vector of length $$K$$), and $$\varepsilon/K$$ is added to every component. That is, the correct class gets $$1-\varepsilon$$, and the remaining $$\varepsilon$$ is divided evenly among all classes (the correct class also gets a share $$\varepsilon/K$$), which keeps the model from being overconfident about the training labels. The loss is then $$-\sum_k \tilde y_k \log\operatorname{softmax}(z)_k$$, which reduces to Eq. (6) when $$\varepsilon = 0$$.

```python
# ---------- NumPy ----------
# z: (B, K) logits, y: (B,) integer labels, eps: label smoothing ε
def cross_entropy(z, y, eps=0.0):
    B, K = z.shape
    target = np.full((B, K), eps / K)        # Eq. (7): every class first gets ε/K
    # the correct class gets another 1-ε; with eps=0 this is one-hot
    target[np.arange(B), y] += 1 - eps
    # Eq. (6), then average over the batch
    return -(target * log_softmax(z)).sum(axis=1).mean()

# ---------- PyTorch ----------
z = np.random.randn(6, 10).astype(np.float32)
y = np.random.randint(0, 10, 6)
zt, yt = torch.from_numpy(z), torch.from_numpy(y)
print(cross_entropy(z, y), F.cross_entropy(zt, yt).item())   # equal
# equal
print(cross_entropy(z, y, eps=0.1),
      F.cross_entropy(zt, yt, label_smoothing=0.1).item())
```

### 4.3 BCE and regression losses

Not every task is "pick one class out of K". This subsection covers the losses of two other common kinds of tasks.

**Binary classification / multi-label.** Each output independently answers a "yes or no" question; after a sigmoid it represents the "probability of being 1", $$\hat p$$, and the loss is the **binary cross-entropy** (BCE):

<span id="eq-8"></span>

$$
\mathcal{L}_{\text{BCE}} = -\big[\,y\log\hat p + (1 - y)\log(1 - \hat p)\,\big], \qquad \hat p = \operatorname{sigmoid}(z). \tag{8}
$$

Here $$z$$ is the logit of this output (a real number), $$\hat p \in (0, 1)$$ is the predicted probability of "yes", and $$y \in \{0, 1\}$$ is the true answer. When $$y = 1$$ the loss is $$-\log\hat p$$, and when $$y = 0$$ it is $$-\log(1 - \hat p)$$, which amounts to cross-entropy with just two classes.

The discriminator loss of a GAN is BCE (see [the GAN post, Section 3](/deep-learning/en/generative-models-2-gan/#3-gan-theory-and-derivation)). You should use `F.binary_cross_entropy_with_logits(logits, y)`: it fuses the sigmoid and the log, and stays accurate when the logits are large. Substituting $$\hat p = 1/(1 + e^{-z})$$ into Eq. (8) and simplifying gives an equivalent form that cannot overflow:

$$
\mathcal{L}_{\text{BCE}} = \max(z, 0) - z\,y + \log\big(1 + e^{-\lvert z\rvert}\big),
$$

where $$e^{-\lvert z\rvert} \le 1$$, so it can be computed accurately for any $$z$$. Conversely, with the form that computes $$\hat p$$ first and then takes the log, at $$z = 30$$ the value $$\hat p$$ rounds to 1 in float32, $$\log(1 - \hat p) = \log 0$$, and PyTorch can only clamp it to $$-100$$.

**Regression.** When the output is a continuous number, we directly measure the distance between the prediction $$\hat y$$ and the target $$y$$ (averaged over all output components and samples):

- **MSE** (mean squared error): $$\lVert y - \hat y\rVert^2$$, the sum of the squared differences of the components. The noise prediction of diffusion models uses it.
- **L1** (mean absolute error): $$\lvert y - \hat y\rvert$$, the sum of the absolute differences of the components. Large errors are not amplified by squaring, so it is insensitive to outliers, and it is often used for image reconstruction.
- **Huber**: a compromise between the two. Let the error be $$r = \lvert y - \hat y\rvert$$; when $$r < \delta$$ it takes $$\tfrac12 r^2$$, otherwise it takes $$\delta(r - \tfrac12\delta)$$, where $$\delta$$ is the threshold between the two regimes (commonly 1).

```python
# ---------- NumPy ----------
def bce_with_logits(z, y):                   # the stable form after simplifying Eq. (8)
    return (np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))).mean()
def mse(y_hat, y): return ((y_hat - y) ** 2).mean()
def l1(y_hat, y):  return np.abs(y_hat - y).mean()
def huber(y_hat, y, delta=1.0):              # squared when |r| < δ, linear otherwise
    r = np.abs(y_hat - y)
    return np.where(r < delta, 0.5 * r**2, delta * (r - 0.5 * delta)).mean()

# ---------- PyTorch ----------
z = np.array([30.0, -2.0, 0.5], dtype=np.float32)
y = np.array([0.0, 0.0, 1.0], dtype=np.float32)
zt, yt = torch.from_numpy(z), torch.from_numpy(y)
# both are 10.20
print(bce_with_logits(z, y),
      F.binary_cross_entropy_with_logits(zt, yt).item())
# Output: 33.53: sigmoid(30) rounds to 1, and log 0 is clamped to -100
print(F.binary_cross_entropy(torch.sigmoid(zt), yt).item())
a = np.random.randn(100).astype(np.float32)
b = 3 * np.random.randn(100).astype(np.float32)
at, bt = torch.from_numpy(a), torch.from_numpy(b)
print(mse(a, b) - F.mse_loss(at, bt).item(),
      l1(a, b) - F.l1_loss(at, bt).item(),
      huber(a, b) - F.huber_loss(at, bt, delta=1.0).item())   # all ≈ 0
```

## 5. Backpropagation and autograd

Training a neural network means minimizing the loss with gradient descent, which requires the gradient of the loss with respect to every parameter (for the definition of the gradient see [Section 1.1](#11-basic-concepts)). A network has thousands of parameters, and computing the partial derivatives one by one is too slow. This section introduces how to compute all the gradients efficiently in one go (backpropagation), writes it by hand in NumPy and checks the result, then covers a few behaviors of PyTorch's automatic differentiation (autograd) that need attention, and finally implements a minimal autograd from scratch.

### 5.1 The computation graph and the chain rule

The **forward computation** is the process of going step by step from the input to the loss. It can be drawn as a **computation graph**: each node is an intermediate result (a tensor), and each edge says "this result is obtained from which inputs through which operation". **Backpropagation** starts from the loss and goes backward along the graph, computing gradients node by node with the chain rule. If $$y$$ is computed from $$x$$ and the loss $$\mathcal{L}$$ is computed from $$y$$, then

<span id="eq-9"></span>

$$
\frac{\partial\mathcal{L}}{\partial x} = \frac{\partial\mathcal{L}}{\partial y}\cdot\frac{\partial y}{\partial x}. \tag{9}
$$

Here $$\partial\mathcal{L}/\partial y$$ is the gradient of the loss with respect to the output of this operation (passed back from later in the graph), and $$\partial y/\partial x$$ is the local derivative of this operation itself (it depends only on this one operation); multiplying the two gives the gradient of the loss with respect to the input. When $$x$$ and $$y$$ are vectors, $$\partial y/\partial x$$ is a matrix (the Jacobian matrix, whose $$(i, j)$$ entry is $$\partial y_i/\partial x_j$$), and the multiplication becomes a matrix multiplication.

So every operation only needs to know "the gradient of its output" to compute "the gradient of its input". Below, we take a two-layer MLP with cross-entropy as an example, write out all the gradients by hand, and compare with the result of autograd. The forward computation is (here the shape of $$W_1$$ is taken directly as $$d_{\text{in}} \times d_{\text{hid}}$$, which saves the transpose):

<span id="eq-10"></span>

$$
h_{\text{pre}} = xW_1 + b_1,\quad h = \operatorname{ReLU}(h_{\text{pre}}),\quad z = hW_2 + b_2,\quad \mathcal{L} = \frac1B\sum_{i=1}^{B} \operatorname{CE}(z_i, y_i). \tag{10}
$$

Here $$x \in \mathbb{R}^{B \times d_{\text{in}}}$$ is a batch of inputs and $$y_i$$ is the class of sample $$i$$; $$W_1 \in \mathbb{R}^{d_{\text{in}} \times d_{\text{hid}}}$$ and $$b_1 \in \mathbb{R}^{d_{\text{hid}}}$$ are the first layer, and $$d_{\text{hid}}$$ is the hidden width (`H` in the code); $$h_{\text{pre}}$$ is the value before the activation (the pre-activation) and $$h$$ is the hidden layer after the activation, both of shape $$B \times d_{\text{hid}}$$; $$W_2 \in \mathbb{R}^{d_{\text{hid}} \times K}$$ and $$b_2 \in \mathbb{R}^{K}$$ are the second layer, $$z \in \mathbb{R}^{B \times K}$$ is the logits, and $$z_i$$ is its $$i$$-th row; $$\operatorname{CE}(z_i, y_i)$$ is the cross-entropy of a single sample, that is, [Eq. (6)](#eq-6).

Going from back to front with the chain rule gives each gradient. The first row is the key one: for a single sample, let $$p = \operatorname{softmax}(z_i)$$, write Eq. (6) as $$-z_{i,y_i} + \log\sum_j e^{z_{ij}}$$ and differentiate with respect to $$z_{ik}$$, which gives $$p_k - \mathbb{1}[k = y_i]$$, that is, "the predicted probability minus the one-hot label"; dividing by $$B$$ is because the loss averages over the batch.

| Gradient | Formula | Notes |
|---|---|---|
| $$\partial\mathcal{L}/\partial z$$ | $$(\operatorname{softmax}(z) - \text{onehot}(y))/B$$ | The gradient of softmax + cross-entropy has a very clean form |
| $$\partial\mathcal{L}/\partial W_2$$ | $$h^\top\,\partial\mathcal{L}/\partial z$$ | Linear layer: weight gradient = input transposed × output gradient |
| $$\partial\mathcal{L}/\partial b_2$$ | Sum over the batch | |
| $$\partial\mathcal{L}/\partial h$$ | $$\partial\mathcal{L}/\partial z\;W_2^\top$$ | Linear layer: input gradient = output gradient × weight transposed |
| $$\partial\mathcal{L}/\partial h_{\text{pre}}$$ | $$\partial\mathcal{L}/\partial h \odot \mathbb{1}[h_{\text{pre}} > 0]$$ | ReLU lets gradients through only at positive positions |
| $$\partial\mathcal{L}/\partial W_1$$, $$\partial\mathcal{L}/\partial b_1$$ | $$x^\top\,\partial\mathcal{L}/\partial h_{\text{pre}}$$, sum over the batch | The same rules as the second layer |

In the table, $$\text{onehot}(y)$$ is the $$B \times K$$ matrix formed by writing each sample's label as a one-hot vector; $$\odot$$ is the elementwise product; $$\mathbb{1}[h_{\text{pre}} > 0]$$ tests every element of $$h_{\text{pre}}$$ for being greater than 0, giving a 0/1 matrix of the same shape (the derivative of ReLU is 1 on the positive side and 0 on the negative side). The bias gradient is "summed over the batch" because the same $$b$$ is added to every row of the batch, and every row contributes a share of the gradient.

How can we make sure the hand-written gradient formulas are correct? A common method is the **gradient check**: add and subtract a very small $$\epsilon$$ to a parameter $$\theta_j$$, approximate the partial derivative with $$\big(\mathcal{L}(\theta_j + \epsilon) - \mathcal{L}(\theta_j - \epsilon)\big)/2\epsilon$$ (a **finite difference**), and compare with the value given by the formula. It needs two forward passes per parameter, which is too slow, so it is used only for checking. The code below first writes the forward and backward passes in NumPy, and then compares them with finite differences and with PyTorch autograd:

```python
rng = np.random.default_rng(0)
B, Din, H, K = 8, 5, 16, 3
x, y = rng.standard_normal((B, Din)), rng.integers(0, K, B)
W1, b1 = rng.standard_normal((Din, H)) * 0.5, np.zeros(H)
W2, b2 = rng.standard_normal((H, K)) * 0.5, np.zeros(K)

# ---------- NumPy: forward + hand-written backward ----------
def forward_backward(W1, b1, W2, b2):
    h_pre = x @ W1 + b1                          # Eq. (10)
    h = np.maximum(0, h_pre)
    z = h @ W2 + b2
    p = softmax(z)
    loss = -np.log(p[np.arange(B), y]).mean()
    # (softmax(z) - onehot(y)) / B
    dz = p.copy(); dz[np.arange(B), y] -= 1; dz /= B
    # input transposed × output gradient; bias: sum over the batch
    dW2, db2 = h.T @ dz, dz.sum(0)
    dh = dz @ W2.T                               # output gradient × weight transposed
    # ReLU: only positions with h_pre > 0 have gradient
    dh_pre = dh * (h_pre > 0)
    dW1, db1 = x.T @ dh_pre, dh_pre.sum(0)
    return loss, [dW1, db1, dW2, db2]

loss, grads = forward_backward(W1, b1, W2, b2)

# ---------- Comparison 1: numerical gradient by finite differences ----------
def numerical_grad(param, i, eps=1e-5):          # (L(θ+ε) - L(θ-ε)) / 2ε
    old = param.flat[i]
    param.flat[i] = old + eps; lp = forward_backward(W1, b1, W2, b2)[0]
    param.flat[i] = old - eps; lm = forward_backward(W1, b1, W2, b2)[0]
    param.flat[i] = old
    return (lp - lm) / (2 * eps)
print(max(abs(numerical_grad(W1, i) - grads[0].flat[i])   # ~1e-10
          for i in range(W1.size)))

# ---------- Comparison 2: PyTorch autograd ----------
P = [torch.tensor(a, requires_grad=True) for a in (W1, b1, W2, b2)]
h = (torch.tensor(x) @ P[0] + P[1]).relu()
F.cross_entropy(h @ P[2] + P[3], torch.tensor(y)).backward()
# Output: ~1e-17
print(max(np.abs(g - p.grad.numpy()).max() for g, p in zip(grads, P)))
```

#### Worked example: one gradient descent step by hand

The simplest "network" has a single parameter $$w$$: the prediction is $$\hat y = wx$$ and the loss is the squared error $$\mathcal{L} = (wx - y)^2$$. Take one sample $$x = 2$$, $$y = 3$$, an initial $$w = 0.5$$ and a learning rate $$\eta = 0.1$$:

1. **Forward**: $$\hat y = 0.5 \times 2 = 1$$, and the loss is $$\mathcal{L} = (1 - 3)^2 = 4$$.
2. **Backward**: by the chain rule, $$\partial\mathcal{L}/\partial w = 2(wx - y)\cdot x = 2 \times (-2) \times 2 = -8$$. The gradient is negative, which means increasing $$w$$ makes the loss smaller.
3. **Update**: $$w \leftarrow 0.5 - 0.1 \times (-8) = 1.3$$.

The prediction after the update is $$1.3 \times 2 = 2.6$$, and the loss drops to $$(2.6 - 3)^2 = 0.16$$. A real network has thousands of parameters, and each step does exactly the same thing, except that the gradients are computed all at once with backpropagation (the NumPy implementation earlier in this section).

#### A minimal runnable example

We repeat the computation above in PyTorch. `requires_grad=True` makes PyTorch record the computation, and `backward()` computes the gradient automatically:

```python
import torch

w = torch.tensor(0.5, requires_grad=True)
x, y = 2.0, 3.0
loss = (w * x - y) ** 2
loss.backward()                               # backward: computes ∂L/∂w
print(loss.item(), w.grad.item())             # 4.0 -8.0
with torch.no_grad():
    w -= 0.1 * w.grad                         # update: w ← w - η·gradient
print(f"{w.item():.2f} {((w * x - y) ** 2).item():.2f}")   # 1.30 0.16
```

### 5.2 A few autograd behaviors

**autograd** is the mechanism by which PyTorch performs backpropagation automatically: during the forward computation it records the computation graph, and when `backward()` is called it computes all the gradients along the graph. It does for us everything we did by hand in [Section 5.1](#51-the-computation-graph-and-the-chain-rule) (for how it works see [Section 5.4](#54-implementing-a-minimal-autograd-from-scratch)). The following behaviors are used often in training code:

- Operations involving tensors with `requires_grad=True` are recorded in the computation graph; `loss.backward()` writes the gradients into the `.grad` of every **leaf tensor**. A leaf tensor is a tensor created directly by the user and not obtained from operations on other tensors; the parameters of a model are all leaf tensors.
- **Gradients accumulate**: if `backward()` is called twice in a row, `.grad` is the sum of the two. This is why `optimizer.zero_grad()` is needed before every training step. The gradient accumulation in [the large-scale training post, Section 3.3](/deep-learning/large-scale-training/#33-梯度累积) makes use of exactly this.
- Operations inside `with torch.no_grad():` do not build a graph; it is used for inference and EMA updates, and saves memory.
- `x.detach()` returns a tensor that shares data but cuts off the gradient. When training the discriminator of a GAN, calling `detach()` on the generated fake images keeps the discriminator's loss from passing gradients into the generator.

```python
w = torch.tensor(2.0, requires_grad=True)
(w * 3).backward(); (w * 3).backward()
print(w.grad)          # 6.0, not 3.0
```

### 5.3 Vanishing and exploding gradients

By the chain rule, the gradient of the first layer of a deep network is a product of many Jacobian matrices ([Section 5.1](#51-the-computation-graph-and-the-chain-rule)). If each layer shrinks the gradient a little, after dozens of layers it is close to 0 (**vanishing gradients**); if each enlarges it a little, it becomes `inf` (**exploding gradients**). The derivatives of sigmoid and tanh are close to 0 in the saturated region, which is the main reason early deep networks were hard to train. The remedies are spread over the following sections: proper initialization ([Section 6](#6-parameter-initialization)), residual connections ([Section 10](#10-residual-connections)), normalization ([Section 11](#11-normalization)), and **gradient clipping**: concatenate the gradients of all parameters into one vector $$g$$, and when the total norm exceeds a threshold $$c$$, scale it down as a whole, which keeps any single update from being too large:

<span id="eq-11"></span>

$$
g \leftarrow g\cdot\min\!\Big(1,\ \frac{c}{\lVert g\rVert}\Big). \tag{11}
$$

Here $$\lVert g\rVert = \sqrt{\sum_j g_j^2}$$ is the L2 norm of this concatenated vector, that is, the square root of the sum of the squares of all the parameter gradients; $$c$$ is the threshold (commonly 1.0). When $$\lVert g\rVert \le c$$ the scaling factor is 1 and the gradient is unchanged; otherwise the whole vector is multiplied by $$c/\lVert g\rVert$$, so the direction stays the same and the total length becomes $$c$$.

In PyTorch it is written `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`, placed after `backward()` and before `optimizer.step()`. It modifies the `.grad` of each parameter in place and returns the total norm before clipping (this is often logged during training to see whether training is stable).

```python
# ---------- NumPy ----------
def clip_grad_norm(grads, c):                    # Eq. (11)
    # L2 norm of the vector obtained by concatenating all parameter gradients
    total = np.sqrt(sum((g ** 2).sum() for g in grads))
    scale = min(1.0, c / (total + 1e-6))
    return [g * scale for g in grads], total

# ---------- PyTorch ----------
gs = [np.random.randn(3, 4), np.random.randn(5)]
params = [torch.zeros(g.shape, dtype=torch.float64, requires_grad=True)
          for g in gs]
for p, g in zip(params, gs):
    p.grad = torch.tensor(g)
# scales .grad in place, returns the norm before scaling
total_pt = torch.nn.utils.clip_grad_norm_(params, 1.0)
clipped, total = clip_grad_norm(gs, 1.0)
print(total, total_pt.item())                                # equal
# Output: 0
print(max(np.abs(a - p.grad.numpy()).max() for a, p in zip(clipped, params)))
```

### 5.4 Implementing a minimal autograd from scratch

The mechanism behind autograd is not complicated, and a usable version can be written in under a hundred lines of Python [[13]](#ref-13). Here we handle only scalars (each node is one number), and the idea is exactly the same as in PyTorch:

1. **Build the graph during the forward pass.** Each operation (add, multiply, tanh, …) returns a new node `out`, remembers which nodes it was computed from (`_parents`), and attaches a `_backward` function that spells out the local derivative of this operation, that is, the $$\partial y/\partial x$$ in [Eq. (9)](#eq-9).
2. **Call them in topological order during the backward pass.** `backward()` first does a **topological sort** of the computation graph: it arranges the nodes in a list so that every node comes after the input nodes it was computed from. Then it walks backward from the loss, calling each node's `_backward` in turn, multiplying `out.grad` (the gradient of the loss with respect to `out`) by the local derivative and adding the result to the `.grad` of the input nodes. Walking backward guarantees that when a node is processed, all the later nodes that use it have already passed their gradients back.
3. **Gradients accumulate with `+=`.** A node may be used several times (`x1` in the example below), and its gradient is the sum of the gradients passed back along each path. This is also why PyTorch's `.grad` accumulates by default ([Section 5.2](#52-a-few-autograd-behaviors)).

```python
import math

class Value:
    """A scalar node. data is the value, grad is ∂L/∂(this node),
    and _backward passes grad on to the input nodes."""
    def __init__(self, data, parents=()):
        self.data, self.grad = float(data), 0.0
        self._parents, self._backward = parents, lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))
        def _backward():                         # ∂(a+b)/∂a = ∂(a+b)/∂b = 1
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))
        def _backward():                         # ∂(ab)/∂a = b, ∂(ab)/∂b = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))
        def _backward():                         # tanh'(u) = 1 - tanh(u)²
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    __radd__, __rmul__ = __add__, __mul__        # support 2 * a, 1 + a

    def backward(self):
        order, seen = [], set()
        # topological sort: a node comes after all of its inputs
        def visit(v):
            if v not in seen:
                seen.add(v)
                for p in v._parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0                          # ∂L/∂L = 1
        # walk from output to input; each node's grad is complete by now
        for v in reversed(order):
            v._backward()

# ---------- Build a "neuron" with Value: L = tanh(w1·x1 + w2·x2 + b)·x1 ----
x1, x2 = Value(2.0), Value(-1.0)
w1, w2, b = Value(0.3), Value(-0.5), Value(0.1)
# x1 is used twice, so its gradient is the sum over two paths
L = (w1 * x1 + w2 * x2 + b).tanh() * x1
L.backward()

# ---------- PyTorch ----------
t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
     for k, v in dict(x1=2.0, x2=-1.0, w1=0.3, w2=-0.5, b=0.1).items()}
Lt = torch.tanh(t["w1"] * t["x1"] + t["w2"] * t["x2"] + t["b"]) * t["x1"]
Lt.backward()
for name, v in dict(x1=x1, x2=x2, w1=w1, w2=w2, b=b).items():
    print(name, v.grad, t[name].grad.item())     # the two columns are the same
```

PyTorch's autograd builds on this by replacing the nodes with tensors, writing each operation's `_backward` in matrix form (for example the two rules for linear layers in the table in [Section 5.1](#51-the-computation-graph-and-the-chain-rule)), and adding a GPU implementation; the principle is the same.

## 6. Parameter initialization

Before training starts, the weights of the network must first be set to random initial values. The scale of the initial values determines whether signals and gradients are amplified or shrunk from layer to layer, and if it is chosen badly, a deep network cannot be trained from the very start. This section explains how to choose the initialization, and the trick of "initializing a certain layer to 0" that appears again and again on this site.

### 6.1 Why variance matters

**Variance** $$\operatorname{Var}(\cdot)$$ measures how far a random quantity deviates from its own mean; it is the expectation (average) of "the squared difference from the mean", and the standard deviation is its square root, which can be understood as the typical size of the quantity. Initialization is about how the variance of the activations in each layer changes with depth.

Consider one linear transformation $$y = Wx$$ (bias omitted; $$x \in \mathbb{R}^{d_{\text{in}}}$$ is the input vector, and component $$i$$ of $$y$$ is $$y_i = \sum_j W_{ij}x_j$$). If the components of $$x$$ are independent with mean 0 and variance $$v$$, and the entries of $$W$$ are independent with mean 0 and variance $$s^2$$, then each output component is a sum of $$d_{\text{in}}$$ products, and its variance is

<span id="eq-12"></span>

$$
\operatorname{Var}(y_i) = \sum_{j=1}^{d_{\text{in}}} \operatorname{Var}(W_{ij}x_j) = d_{\text{in}}\,s^2\,v. \tag{12}
$$

The first equality uses "the variance of a sum of independent random quantities equals the sum of the variances", and the second uses "the variance of the product of two independent, zero-mean random quantities equals the product of the variances". So each layer multiplies the variance by $$d_{\text{in}}\,s^2$$. For the signal to be neither amplified nor shrunk from layer to layer, we need $$d_{\text{in}}\,s^2 \approx 1$$ (and then account for the effect of the activation function). The two commonly used initializations fix the weight variance in exactly this way ($$d_{\text{in}}$$ and $$d_{\text{out}}$$ are the input and output dimensions of the layer, also called fan-in and fan-out):

| Method | Weight variance | Suitable for |
|---|---|---|
| Xavier (Glorot) [[3]](#ref-3) | $$\frac{2}{d_{\text{in}} + d_{\text{out}}}$$ | tanh, sigmoid, linear |
| Kaiming (He) [[3]](#ref-3) | $$\frac{2}{d_{\text{in}}}$$ | ReLU (ReLU zeroes half of the values and halves the variance, so the numerator is 2) |

The default initialization of `nn.Linear` and `nn.Conv2d` is a uniform-distribution variant of Kaiming, and in most cases it does not need to be changed by hand.

Below we pass 4096 random inputs through a network of 30 layers of width 512 and look at the standard deviation of the last layer's activations (ideally it stays on the order of 1). $$\mathcal{N}(0, s^2)$$ denotes a normal distribution with mean 0 and variance $$s^2$$:

| Initialization | tanh | ReLU |
|---|---|---|
| $$\mathcal{N}(0, 0.01^2)$$ | 4e-20 (vanishes) | 1e-24 (vanishes) |
| $$\mathcal{N}(0, 1)$$ | 0.98 (all saturated at ±1) | 7e35 (explodes) |
| Xavier | 0.14 | 2e-5 (too small for ReLU) |
| Kaiming | 0.56 | 0.70 |

With $$\mathcal{N}(0,1)$$ and tanh the standard deviation looks normal, but in fact almost all values have been squashed to ±1; the gradients are then close to 0, and training is equally stuck.

```python
rng = np.random.default_rng(0)
# n inputs through a network of L layers of width d
def final_std(std_of, act, L=30, d=512, n=4096):
    h = rng.standard_normal((n, d))
    for _ in range(L):
        W = rng.standard_normal((d, d)) * std_of(d)   # weights ~ N(0, s²)
        h = act(h @ W)
    return h.std()

inits = {"N(0, 0.01²)": lambda d: 0.01,
         "N(0, 1)":     lambda d: 1.0,
         "Xavier":      lambda d: np.sqrt(2 / (d + d)),   # 2/(d_in+d_out)
         "Kaiming":     lambda d: np.sqrt(2 / d)}         # variance 2/d_in
with np.errstate(over="ignore", invalid="ignore"):
    for name, std_of in inits.items():
        t, r = final_std(std_of, np.tanh), final_std(std_of, relu)
        print(f"{name:12s} tanh {t:.2g}   relu {r:.2g}")

# ---------- PyTorch: built-in initializers, same standard deviations as above ----------
# shape (d_out, d_in), fan_in = 512
w = torch.empty(512, 512)
print(nn.init.xavier_normal_(w).std().item(), np.sqrt(2 / 1024))
print(nn.init.kaiming_normal_(w, nonlinearity="relu").std().item(),
      np.sqrt(2 / 512))
```

### 6.2 Zero initialization: letting a new module start by "doing nothing"

When adding a new branch to a network that has already been trained, we often **initialize the last layer of the branch to 0**. The output of the new branch is then 0 at the start of training, the whole network is exactly the same as before, and training starts from a known good point. Several examples on this site:

- adaLN-Zero in [the DiT post](/deep-learning/en/dit/): the gating coefficient of every block is initialized to 0, so each block is an identity map at the start.
- The zero convolution in [the ControlNet post](/deep-learning/controlnet/): at the start, the control branch has no effect at all on the frozen U-Net.
- $$B = 0$$ in [the LoRA post](/deep-learning/lora/): $$\Delta W = BA$$ is 0 at the start.

Note that we cannot initialize **all** layers to 0: the neurons of the same layer (each output component) would get exactly the same gradient, stay the same after the update, and remain identical forever, so the whole layer is equivalent to a single neuron; this is called the failure to break symmetry. One role of random initialization is to make every neuron different at the start. The examples above zero only the last layer, while the earlier layers are still randomly initialized, so gradients can flow; see [the ControlNet post, Section 4.4](/deep-learning/controlnet/#44-全零的权重为什么还能学).

## 7. Optimizers and learning rates

The **optimizer** updates the parameters according to the gradient, and the **learning rate** determines how far each step goes. This section goes from the simplest SGD to today's default choice, AdamW, then covers learning-rate schedules and EMA, and finally compares several optimizers in a small experiment.

### 7.1 From SGD to AdamW

**SGD** (stochastic gradient descent) is the most basic optimizer: at each step it randomly takes a small batch of data (a mini-batch), computes the gradient $$g$$ of the loss with respect to the parameters, and takes a small step along the negative gradient. "Stochastic" means that the gradient is estimated from a randomly drawn small batch of data rather than from all of the data:

<span id="eq-13"></span>

$$
\theta \leftarrow \theta - \eta\,g. \tag{13}
$$

Here $$\theta$$ is all the parameters, $$g = \partial\mathcal{L}/\partial\theta$$ is the gradient computed on the current mini-batch (with the same shape as $$\theta$$), $$\eta$$ is the learning rate (for example 0.1 or 1e-3), and $$\leftarrow$$ means updating $$\theta$$ with the result on the right.

**Momentum**: replace the current gradient with an accumulation of the gradients of past steps, decayed by a ratio, which reduces oscillation and speeds up movement in a consistent direction:

<span id="eq-14"></span>

$$
m \leftarrow \beta m + g, \qquad \theta \leftarrow \theta - \eta\,m. \tag{14}
$$

Here $$m$$ is called the **momentum buffer** (with the same shape as $$\theta$$, initially 0); it accumulates the gradients of past steps, with earlier gradients weighted less; $$\beta \in [0, 1)$$ is the momentum coefficient, commonly 0.9, and $$\beta = 0$$ gives plain SGD. When the gradient direction flips back and forth between steps, positive and negative contributions cancel; when the direction is consistent, they keep accumulating and the steps get larger and larger. Eq. (14) is how PyTorch's `torch.optim.SGD` writes it; there is no $$1 - \beta$$ in front of $$g$$, so $$m$$ is a decayed accumulation rather than an average: when the gradient is always $$g$$, $$m$$ tends to $$g/(1 - \beta)$$ (which is $$10g$$ for $$\beta = 0.9$$). It differs from the first moment of Adam below (an exponential moving average) only by a constant factor $$1/(1 - \beta)$$, which is effectively absorbed into the learning rate.

**Adam** [[4]](#ref-4) maintains both the first moment $$m$$ and the second moment $$v$$ of the gradient, and the step size of each parameter is scaled adaptively according to the size of its own gradient:

<span id="eq-15"></span>

$$
\begin{aligned}
m &\leftarrow \beta_1 m + (1 - \beta_1)\,g, & v &\leftarrow \beta_2 v + (1 - \beta_2)\,g^2,\\
\hat m &= m/(1 - \beta_1^t), & \hat v &= v/(1 - \beta_2^t),\\
\theta &\leftarrow \theta - \eta\,\hat m/(\sqrt{\hat v} + \epsilon).
\end{aligned} \tag{15}
$$

Here $$m$$ is a moving average of the gradient, called the **first moment** (an estimate of the mean of the gradient); $$v$$ is a moving average of the elementwise squared gradient $$g^2$$, called the **second moment** (an estimate of the size of the gradient); both have the same shape as $$\theta$$ and start at 0. $$\beta_1, \beta_2$$ are their decay coefficients, commonly $$\beta_1 = 0.9$$ and $$\beta_2 = 0.999$$; $$t$$ is the current step number (starting from 1), and $$\beta_1^t$$ is $$\beta_1$$ to the power $$t$$; $$\epsilon$$ is a small constant that prevents division by 0 (commonly 1e-8); the squares, square roots and divisions are all elementwise.

The update $$\hat m/\sqrt{\hat v}$$ amounts to dividing each parameter's gradient by its own typical size, so the distance each parameter moves per step is on the order of $$\eta$$, regardless of the absolute size of the gradient. $$\hat m, \hat v$$ are the **bias correction**: $$m, v$$ start from 0 and are too small in the first few steps, and dividing by $$1 - \beta^t$$ compensates for that.

**AdamW** [[4]](#ref-4): weight decay (multiplying the parameters by a number slightly less than 1 at each step, which keeps the weights from getting too large), if written as "add $$\lambda\theta$$ to the gradient", is scaled by $$\sqrt{\hat v}$$ together with the gradient in Adam, and the effect is wrong. AdamW **decouples** it from the gradient update, and at each step, separately from the Adam update, does

<span id="eq-16"></span>

$$
\theta \leftarrow \theta - \eta\lambda\theta. \tag{16}
$$

Here $$\lambda$$ is the weight decay coefficient (commonly 0.01 to 0.1), which shrinks the parameters to $$1 - \eta\lambda$$ times their value at each step. For the relation between weight decay and "L2 regularization" see [Section 8.2](#82-regularization-l2-and-l1).

This is now the default optimizer for training Transformers and diffusion models. Adam stores two extra states, $$m$$ and $$v$$, for every parameter, which is the main reason optimizer states take up so much GPU memory for large models ([the large-scale training post, Section 3.1](/deep-learning/large-scale-training/#31-显存账本)).

Below we write SGD with momentum and AdamW in NumPy, give the same sequence of random gradients to them and to `torch.optim`, and the parameter trajectories are exactly the same:

```python
# ---------- NumPy ----------
class SGD:
    def __init__(self, lr, momentum=0.0):
        self.lr, self.beta, self.m = lr, momentum, 0.0
    def step(self, theta, g):
        # Eq. (14); with momentum=0 this is Eq. (13)
        self.m = self.beta * self.m + g
        return theta - self.lr * self.m

class AdamW:                                     # with weight_decay=0 this is Adam
    def __init__(self, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0):
        self.lr, self.eps, self.wd = lr, eps, weight_decay
        self.b1, self.b2 = betas
        self.m = self.v = 0.0
        self.t = 0
    def step(self, theta, g):
        self.t += 1
        # Eq. (16): decoupled weight decay
        theta = theta - self.lr * self.wd * theta
        # Eq. (15): first moment
        self.m = self.b1 * self.m + (1 - self.b1) * g
        # second moment (elementwise square)
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        m_hat = self.m / (1 - self.b1 ** self.t)                  # bias correction
        v_hat = self.v / (1 - self.b2 ** self.t)
        return theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

# ---------- Comparison: same gradients fed to the NumPy version and torch.optim ----------
theta0, grads = np.random.randn(10), [np.random.randn(10) for _ in range(20)]
pairs = [(SGD(0.1, momentum=0.9),
          lambda p: torch.optim.SGD([p], lr=0.1, momentum=0.9)),
         (AdamW(1e-2, weight_decay=0.1),
          lambda p: torch.optim.AdamW([p], lr=1e-2, weight_decay=0.1))]
for ours, make_theirs in pairs:
    theta, p = theta0.copy(), torch.tensor(theta0, requires_grad=True)
    theirs = make_theirs(p)
    for g in grads:
        theta = ours.step(theta, g)
        p.grad = torch.tensor(g); theirs.step()
    # Output: ~1e-16
    print(type(ours).__name__, np.abs(theta - p.detach().numpy()).max())
```

### 7.2 Learning-rate schedules

The learning rate is the most important hyperparameter, and it does not have to stay fixed during training. A **learning-rate schedule** specifies how the learning rate changes with the training step. The most common schedule is **warmup + cosine decay**: over the first few hundred to few thousand steps the rate rises linearly from 0 to its maximum, and after that it falls along a cosine curve to 0 (or to a very small value). The role of warmup is to avoid overly large steps early in training, when Adam's second-moment estimate is not yet accurate.

<span id="eq-17"></span>

$$
\eta(s) = \begin{cases}\eta_{\max}\cdot\dfrac{s}{s_{\text{warm}}}, & s < s_{\text{warm}}\\[2mm] \eta_{\max}\cdot\dfrac12\Big(1 + \cos\big(\pi\,\dfrac{s - s_{\text{warm}}}{S - s_{\text{warm}}}\big)\Big), & s \ge s_{\text{warm}}\end{cases} \tag{17}
$$

Here $$s$$ is the current training step, $$\eta(s)$$ is the learning rate used at step $$s$$, $$\eta_{\max}$$ is the maximum learning rate, $$s_{\text{warm}}$$ is the number of warmup steps, and $$S$$ is the total number of steps. In the cosine part, the fraction $$\frac{s - s_{\text{warm}}}{S - s_{\text{warm}}}$$ grows from 0 to 1, $$\cos$$ falls from 1 to $$-1$$, and the whole bracket multiplied by $$\frac12$$ falls smoothly from 1 to 0.

<figure>
<img src="/deep-learning/assets/nn-basics/warmup-cosine-en.png" alt="Learning-rate curve of warmup plus cosine decay" style="max-width:520px">
<figcaption>The schedule curve for 1000 total steps, 100 warmup steps and a maximum learning rate of 1e-3.</figcaption>
</figure>

```python
import math

def lr_at(step, total=1000, warm=100, base=1e-3):       # Eq. (17)
    if step < warm:
        # steps start from 0, so use step+1
        return base * (step + 1) / warm
    progress = (step - warm) / (total - warm)            # 0 → 1
    return base * 0.5 * (1 + math.cos(math.pi * progress))

# ---------- PyTorch: LambdaLR returns a "multiple of the base learning rate" ----------
opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1e-3)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s) / 1e-3)
lrs = []
for s in range(1000):
    lrs.append(opt.param_groups[0]["lr"])
    # call sched.step() once per training step
    opt.step(); sched.step()
print(max(abs(a - lr_at(s)) for s, a in enumerate(lrs)))   # ~1e-19
```

### 7.3 EMA: a moving average of the parameters

**EMA** (exponential moving average) is a "smoothed" copy of the parameters kept separately during training. It does not take part in gradient computation, and at each step it moves a little closer to the current parameters according to the following formula:

<span id="eq-18"></span>

$$
\theta_{\text{EMA}} \leftarrow \mu\,\theta_{\text{EMA}} + (1 - \mu)\,\theta, \qquad \mu \approx 0.999 \sim 0.9999. \tag{18}
$$

Here $$\theta$$ is the current parameters just updated by the optimizer, $$\theta_{\text{EMA}}$$ is the separately kept smoothed parameters (a copy of $$\theta$$ at the start of training), and $$\mu$$ is the decay coefficient: at each step we keep a fraction $$\mu$$ of the old value and mix in a fraction $$1 - \mu$$ of the current value. $$\theta_{\text{EMA}}$$ amounts to an average of the parameters over the last $$1/(1 - \mu)$$ steps or so, which smooths out the jitter caused by SGD noise. Diffusion models almost always sample with EMA weights, which works noticeably better than the raw weights of the last step.

```python
ema = copy.deepcopy(model).eval().requires_grad_(False)
@torch.no_grad()
def ema_update(ema, model, mu=0.999):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(mu).add_(pm, alpha=1 - mu)
```

### 7.4 A small experiment: three optimizers

On a three-class two-dimensional spiral dataset, we compare SGD, SGD + momentum and Adam with a 4-layer MLP with residual connections, training each for 1500 steps (batch 128).

<figure>
<img src="/deep-learning/assets/nn-basics/optimizers.png" alt="Training loss of SGD, momentum and Adam on spiral data" style="max-width:620px">
<figcaption>All three optimizers can train this small problem well (validation accuracy 0.98–0.99). Adam works with the default learning rate 1e-3, while SGD needs the learning rate tuned to around 0.1.</figcaption>
</figure>

What this result shows is that on a small, simple problem the optimizers do not differ much, and **getting the learning rate right matters more than which optimizer you pick**. The advantage of Adam lies mainly in being less sensitive to the learning rate, and in staying stable when the gradient scales of different parameters differ greatly (for example the embedding layer and the attention layers of a Transformer), which is exactly why large models all use AdamW.

## 8. Regularization and train / eval modes

The goal of training is not to reach a low loss on the training set but to make the model perform well on data it has not seen. This section first explains what overfitting is, and then introduces the various methods that prevent it (collectively called regularization): L2 / L1 regularization, dropout and other common techniques, and finally explains why layers such as dropout need to distinguish training mode from inference mode.

### 8.1 Underfitting, overfitting and generalization

The error of a model on the training set is called the **training error**, and its error on new data that did not take part in training is called the **generalization error**; in practice, the error on the validation set (the **validation error**) is used to estimate it. Comparing the two gives three cases:

- **Underfitting**: both the training error and the validation error are high. The model is too simple, or has not been trained enough, and has not even learned the patterns in the training data.
- **Overfitting**: the training error is very low and the validation error is clearly higher. The model has "memorized" the noise and accidental details of the training data, which do not hold on new data.
- **Good generalization**: both are low and not far apart.

The more parameters a model has and the less training data there is, the easier it is to overfit. Here is a minimal example: the true function is $$\sin(2\pi x)$$, there are only 10 noisy training points, and we fit them with a degree-9 polynomial $$\hat y = \theta_0 + \theta_1 x + \dots + \theta_9 x^9$$ (10 parameters $$\theta_0, \dots, \theta_9$$, as many as the training points).

<figure>
<img src="/deep-learning/assets/nn-basics/overfit.png" alt="A degree-9 polynomial fitting 10 points: without regularization it oscillates wildly, with a small λ it stays close to the true function, and with a large λ it is almost a straight line">
<figcaption>The polynomial without regularization (λ = 0, orange) passes through every training point but oscillates wildly between the points, which is overfitting; with a little L2 regularization (λ = 1e-6, blue; λ is the regularization strength, see Section 8.2) the curve is close to the true function; when the regularization is too strong (λ = 1, green) the curve is almost flat, which is underfitting.</figcaption>
</figure>

### 8.2 Regularization: L2 and L1

**Regularization** broadly refers to modifications of the model or the training procedure made to reduce the generalization error (rather than the training error) [[1]](#ref-1). Note that it is a different thing from **normalization** in [Section 11](#11-normalization): normalization is a kind of layer in the network that adjusts activations to a fixed mean and variance, while regularization is a class of methods for preventing overfitting. The two words sound alike, but they are completely different things.

The most direct regularization is to add a **penalty term** to the loss that penalizes overly large parameters:

$$
\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{data}}(\theta) + \lambda\,R(\theta).
$$

Here $$\mathcal{L}_{\text{data}}$$ is the original loss (such as cross-entropy or MSE), which measures how well the training data are fit; $$R(\theta)$$ is the penalty term, which depends only on the parameters and grows as the parameters grow; $$\lambda \ge 0$$ is the regularization strength, a hyperparameter: $$\lambda = 0$$ means no regularization, and the larger $$\lambda$$ is, the more the solution favors small parameters. The two most common penalty terms are:

| Name | $$R(\theta)$$ | Effect on the gradient | Result |
|---|---|---|---|
| **L2 regularization** (ridge) | $$\tfrac12\lVert\theta\rVert^2 = \tfrac12\sum_j \theta_j^2$$ | The gradient gains $$\lambda\theta$$ | All parameters are shrunk evenly, but rarely become exactly 0 |
| **L1 regularization** (lasso) | $$\lVert\theta\rVert_1 = \sum_j \lvert\theta_j\rvert$$ | The gradient gains $$\lambda\operatorname{sign}(\theta)$$ | Many parameters are pushed to exactly 0, giving sparse parameters |

In the table, $$\theta_j$$ is the $$j$$-th parameter and $$\operatorname{sign}(\cdot)$$ is the sign function (1 for positive numbers, −1 for negative numbers); the $$\tfrac12$$ in front of L2 is only there to make the coefficient clean after differentiation. Why does limiting the size of the parameters prevent overfitting? An overfit curve has to turn sharply between the training points, which requires large coefficients that cancel each other (in the example above, $$\lVert\theta\rVert$$ reaches $$4.6 \times 10^6$$ at λ = 0); limiting the parameter size favors smoother, simpler functions.

Below we compare different values of $$\lambda$$ on the example from the previous subsection. For polynomial regression, the MSE loss with L2 regularization has a closed-form solution (just solve a system of linear equations, no gradient descent needed). The code minimizes $$\tfrac12\mathrm{MSE} + \lambda R(\theta)$$ with $$R(\theta) = \tfrac12\lVert\theta\rVert^2$$ as in the table above; the $$\tfrac12$$ in front of the MSE just makes $$\lambda$$ line up with the coefficient in the closed form. In the code, column $$k$$ of $$X$$ is $$x^k$$ and $$n$$ is the number of training points:

```python
rng = np.random.default_rng(1)
f = lambda x: np.sin(2 * np.pi * x)                          # the true function
# 10 training points
x_tr = np.sort(rng.uniform(0, 1, 10))
y_tr = f(x_tr) + 0.2 * rng.standard_normal(10)
# 200 validation points
x_va = rng.uniform(0, 1, 200)
y_va = f(x_va) + 0.2 * rng.standard_normal(200)
# degree-9 polynomial: 10 parameters θ_0..θ_9
feats = lambda x: np.stack([x ** k for k in range(10)], axis=1)

# minimize ½·(1/n)Σ(prediction - y)² + λ·½‖θ‖²
# closed form: θ = (XᵀX + nλI)⁻¹ Xᵀy
def fit(lam):
    X = feats(x_tr)
    n = len(x_tr)
    return np.linalg.solve(X.T @ X + n * lam * np.eye(10), X.T @ y_tr)

for lam in [0, 1e-6, 1e-4, 1e-2, 1]:
    th = fit(lam)
    tr = ((feats(x_tr) @ th - y_tr) ** 2).mean()
    va = ((feats(x_va) @ th - y_va) ** 2).mean()
    norm = np.linalg.norm(th)
    print(f"λ={lam:<6g} train {tr:.3f}  val {va:.3f}  ‖θ‖ {norm:.3g}")
```

| $$\lambda$$ | Training MSE | Validation MSE | $$\lVert\theta\rVert$$ | Situation |
|---|---|---|---|---|
| 0 | 0.000 | 11.4 | 4.6e6 | Overfitting |
| 1e-6 | 0.003 | **0.040** | 27 | Best |
| 1e-4 | 0.014 | 0.065 | 10 | |
| 1e-2 | 0.079 | 0.219 | 1.6 | Starting to underfit |
| 1 | 0.229 | 0.504 | 0.18 | Underfitting |

As $$\lambda$$ increases, the training error rises monotonically, while the validation error first falls and then rises. The regularization strength is a hyperparameter and must be chosen on the validation set, not by looking at the training error.

**L2 regularization and weight decay.** When training with gradient descent, L2 regularization makes the gradient gain $$\lambda\theta$$, and one SGD step becomes

$$
\theta \leftarrow \theta - \eta\,(g + \lambda\theta) = (1 - \eta\lambda)\,\theta - \eta\,g,
$$

that is, "first shrink the parameters by multiplying them by $$1 - \eta\lambda$$, then take a normal gradient step", which is exactly weight decay ([Eq. (16)](#eq-16)). So for SGD the two are exactly equivalent. But for Adam, the $$\lambda\theta$$ added to the gradient is scaled by $$\sqrt{\hat v}$$ together with the gradient, so parameters with large gradients are decayed less, and the two are no longer equivalent; this is why AdamW takes weight decay out separately ([Section 7.1](#71-from-sgd-to-adamw)). Deep learning frameworks usually do not write an L2 term in the loss but set `weight_decay` in the optimizer instead.

```python
# With gradient descent, L2 regularization just adds a term λθ to the gradient;
# for SGD it is exactly equivalent to weight decay
theta, g, lr, lam = np.random.randn(5), np.random.randn(5), 0.1, 0.01
# adding (λ/2)‖θ‖² to the loss makes the gradient gain λθ
step_l2 = theta - lr * (g + lam * theta)
# shrink θ a little first, then take the gradient step
step_wd = (1 - lr * lam) * theta - lr * g
print(np.abs(step_l2 - step_wd).max())                  # 0
```

### 8.3 Dropout

**Dropout** [[5]](#ref-5) is a regularization method designed specifically for neural networks: during training, in each forward pass a random subset of the neurons is "switched off" (their outputs are set to 0), and a different subset is switched off each time. Let the output (activations) of a layer be the vector $$h$$; the output of the dropout layer is

<span id="eq-19"></span>

$$
h' = \frac{m \odot h}{1 - p}, \qquad m_i \sim \operatorname{Bernoulli}(1 - p), \qquad \mathbb{E}[h'] = h. \tag{19}
$$

The meaning of each symbol:

- $$h$$: the input of the dropout layer, usually the output of some hidden layer after its activation, of arbitrary shape (for example $$B \times d_{\text{hid}}$$); $$h_i$$ is its $$i$$-th element.
- $$p$$: the drop probability, a hyperparameter (commonly 0.1 to 0.5).
- $$m$$: the **mask**, a 0/1 array of the same shape as $$h$$, regenerated randomly in every forward pass. $$m_i \sim \operatorname{Bernoulli}(1 - p)$$ means that $$m_i$$ follows a Bernoulli distribution with parameter $$1 - p$$: it is 1 (keep) with probability $$1 - p$$ and 0 (drop) with probability $$p$$, and the $$m_i$$ are independent of one another.
- $$m \odot h$$: the elementwise product, that is, positions where $$m_i = 0$$ are set to 0 and the rest are unchanged.
- $$1/(1 - p)$$: scales up the values that are kept, so that the expectation of the output is unchanged.
- $$h'$$: the output of dropout; $$\mathbb{E}[h']$$ is the expectation (average) over the random mask $$m$$. The expectation of each element is $$\mathbb{E}[h'_i] = (1 - p)\cdot\frac{h_i}{1 - p} + p \cdot 0 = h_i$$, so $$\mathbb{E}[h'] = h$$.

At inference time dropout does nothing ($$h' = h$$). Because we already divided by $$1 - p$$ during training, the expectations of the outputs in the two phases agree, and no further scaling is needed at inference (this way of writing it is called inverted dropout, and it is how PyTorch implements it).

Why does it prevent overfitting? Every neuron may be randomly switched off, so the network cannot rely on a specific combination of a few neurons and can only learn more distributed, more robust features; it can also be seen as training many sub-networks that share parameters at the same time, and averaging them at inference. The "dropping the condition with 10% probability" during classifier-free guidance training of diffusion models uses the same idea on the conditioning input ([the DDPM post, Section 10.2](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg)).

```python
# ---------- NumPy ----------
def dropout(h, p, training, rng=np.random.default_rng(0)):
    if not training or p == 0:
        return h                                        # does nothing at inference
    # mask m: each position is 1 (kept) with probability 1-p
    m = rng.random(h.shape) >= p
    # Eq. (19): scale the kept values by 1/(1-p)
    return h * m / (1 - p)

# ---------- PyTorch ----------
h = np.ones(1_000_000, dtype=np.float32)
out = dropout(h, 0.3, training=True)
# Output: ≈1.0 (expectation unchanged), 1.4286 = 1/(1-0.3), ≈0.3
print(out.mean(), out.max(), (out == 0).mean())
d = nn.Dropout(0.3); ht = torch.from_numpy(h)
d.train(); o = d(ht)
# Agrees with the NumPy version above (different random numbers, slightly different values)
print(o.mean().item(), o.max().item(), (o == 0).float().mean().item())
d.eval()
# Output True True: both are identity maps at inference
print(d(ht).equal(ht), np.array_equal(dropout(h, 0.3, training=False), h))
```

### 8.4 Other common regularization techniques

Besides the two above, the following methods also count as regularization. None of them changes the network structure; they change only the data or the training procedure:

- **Data augmentation**: during training, apply random, label-preserving transformations to each sample, for example random flips, crops and color changes of images, which amounts to getting more training data for free. [The ViT and CLIP post, Section 5.2](/deep-learning/en/vit-clip/#52-what-the-position-embeddings-learn) observes that horizontal flipping makes the positional embeddings learn left-right symmetry.
- **Early stopping**: compute the validation error periodically during training, stop training when the validation error no longer decreases (overfitting begins), and take the parameters saved when the validation error was lowest.
- **Label smoothing**: replace the one-hot target with "$$1 - \varepsilon$$ for the correct class and the rest $$\varepsilon$$ divided evenly", which keeps the model from being overconfident; see [Eq. (7)](#eq-7).
- **More data**: the most fundamental remedy. The more data there is, the harder it is to overfit, which is also why large models, despite having a huge number of parameters, rarely overfit badly on massive data.

### 8.5 train / eval modes

Dropout behaves differently during training and inference, and so does BatchNorm ([Section 11.1](#111-four-kinds-of-normalization)). PyTorch switches between the two modes with `model.train()` and `model.eval()`: they recursively set the `training` flag of every submodule, and layers such as dropout use it to decide how to compute.

What `model.train()` and `model.eval()` switch is the behavior of these layers, **which has nothing to do with whether gradients are computed**. At inference time you need to write both `model.eval()` and `torch.no_grad()`: the former changes the behavior of the layers and the latter turns off the computation graph ([Section 5.2](#52-a-few-autograd-behaviors)). If you forget `model.eval()`, dropout still drops values randomly, and the same input gives a different output every time.

## 9. Convolutional neural networks

The **convolutional neural network** (CNN) is the standard structure for processing images, and the U-Net of diffusion models, the VAE (see [the VAE post, Section 4](/deep-learning/en/generative-models-1-vae/#4-the-vae-derivation)) and the GAN are all built from convolution layers. This section covers the computation and size formula of the convolution layer, downsampling and receptive fields, and the transposed convolution used to enlarge feature maps.

### 9.1 The convolution layer

First, two terms. Inside a network, an image is an array of shape `(C, H, W)`: $$H \times W$$ is the spatial size and $$C$$ is the number of **channels**; the R, G and B of a color image are 3 channels. An array of the same shape output by an intermediate layer of the network is called a **feature map**, and each of its channels can be seen as the response strength, at each position, of one kind of feature (for example an edge in a certain direction).

The **convolution layer** slides a small $$k \times k$$ kernel (also called a filter) over the image, and at each position takes a weighted sum of the $$C_{\text{in}} \times k \times k$$ inputs to give one output value; $$C_{\text{out}}$$ kernels give $$C_{\text{out}}$$ output channels. With stride $$s$$ and ignoring padding, the value of output channel $$o$$ at position $$(i, j)$$ is

<span id="eq-20"></span>

$$
y_{o,i,j} = b_o + \sum_{c=1}^{C_{\text{in}}}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} W_{o,c,u,v}\; x_{c,\,si+u,\,sj+v}. \tag{20}
$$

Here $$x$$ is the input feature map and $$x_{c,a,b}$$ is the value in channel $$c$$, row $$a$$, column $$b$$; $$y_{o,i,j}$$ is the value of output channel $$o$$ in row $$i$$, column $$j$$; $$W$$ is the convolution kernel, of shape $$C_{\text{out}} \times C_{\text{in}} \times k \times k$$, and $$W_{o,c,u,v}$$ is the weight of the $$o$$-th kernel at input channel $$c$$, row $$u$$, column $$v$$ within the kernel; $$b_o$$ is the bias of output channel $$o$$; $$u, v$$ are offsets within the kernel; the **stride** $$s$$ is the step by which the kernel slides each time, so output position $$(i, j)$$ corresponds to the $$k \times k$$ region of the input starting at $$(si, sj)$$. The triple sum means "multiply this region by the kernel elementwise and add everything up". (Strictly speaking this is cross-correlation rather than convolution in the mathematical sense, which flips the kernel; in deep learning it is uniformly called convolution.)

Compared with a fully connected layer, it has two priors: **local connectivity** (each output looks only at a small neighborhood) and **weight sharing** (all positions use the same set of kernels). The number of parameters is $$C_{\text{out}}C_{\text{in}}k^2 + C_{\text{out}}$$, independent of the image size.

The output size (in each spatial dimension) is:

<span id="eq-21"></span>

$$
n_{\text{out}} = \Big\lfloor\frac{n_{\text{in}} + 2p - d(k - 1) - 1}{s}\Big\rfloor + 1, \tag{21}
$$

where $$n_{\text{in}}$$ and $$n_{\text{out}}$$ are the input and output sizes in this dimension (height or width); $$p$$ is the **padding**, with $$p$$ rings of 0 added on each side of the input, used to control the output size and to let edge pixels also sit at the center of the kernel; $$s$$ is the stride; $$d$$ is the **dilation**, the spacing on the input between adjacent elements of the kernel, with the default 1 meaning they are adjacent; $$\lfloor\cdot\rfloor$$ is rounding down. The numerator $$n_{\text{in}} + 2p - d(k - 1) - 1$$ is the padded size minus the width the kernel actually covers, dividing by the stride gives the number of times it can slide, and adding one accounts for the starting position. Several commonly used combinations:

| Setting | Effect | Example |
|---|---|---|
| $$k = 3, s = 1, p = 1$$ | Size unchanged | Convolutions inside a ResBlock |
| $$k = 3, s = 2, p = 1$$ | Size halved | Downsampling in U-Net |
| $$k = 1$$ | Only linear combinations across channels, equivalent to applying the same `nn.Linear` to every pixel | Changing the number of channels, the shortcut branch of a residual |
| $$k = p,\ s = p$$ | Non-overlapping $$p \times p$$ blocks | Patchify in ViT / DiT |

**Convolution is a matrix multiplication.** Unfold the $$C_{\text{in}} \times k \times k$$ inputs corresponding to each output position into a column (this step is called **im2col**, `F.unfold` in PyTorch), and the convolution becomes the kernel matrix `(C_out, C_in·k·k)` multiplied by these columns. This is also one way convolution is implemented on a GPU. Below we first write the quadruple loop directly from Eq. (20), then the im2col version, and compare both with `nn.Conv2d`:

```python
# ---------- NumPy: the quadruple loop, directly from Eq. (20) ----------
# x: (C_in, H, W_), W: (C_out, C_in, k, k), b: (C_out,)
def conv2d_loop(x, W, b, s=1, pad=0):
    C_out, C_in, k, _ = W.shape
    # pad rings of 0 on all four sides
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    H_out = (x.shape[1] - k) // s + 1                   # Eq. (21), d = 1
    W_out = (x.shape[2] - k) // s + 1
    y = np.zeros((C_out, H_out, W_out))
    for o in range(C_out):
        for i in range(H_out):
            for j in range(W_out):
                # (C_in, k, k)
                patch = x[:, s*i : s*i + k, s*j : s*j + k]
                # sum over the three indices c, u, v
                y[o, i, j] = b[o] + (W[o] * patch).sum()
    return y

# ---------- NumPy: im2col, each neighborhood becomes a column, convolution is one matmul ----
def conv2d_im2col(x, W, b, s=1, pad=0):
    C_out, C_in, k, _ = W.shape
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    H_out = (x.shape[1] - k) // s + 1
    W_out = (x.shape[2] - k) // s + 1
    # cols: (C_in·k·k, H_out·W_out), each column is the neighborhood of one output position
    cols = np.stack([x[:, s*i : s*i + k, s*j : s*j + k].ravel()
                     for i in range(H_out) for j in range(W_out)], axis=1)
    y = W.reshape(C_out, -1) @ cols + b[:, None]     # (C_out, H_out·W_out)
    return y.reshape(C_out, H_out, W_out)

# ---------- PyTorch ----------
conv = nn.Conv2d(3, 8, 3, stride=2, padding=1)
x = torch.randn(1, 3, 10, 10)
W, b = conv.weight.detach().numpy(), conv.bias.detach().numpy()
y_pt = conv(x).detach().numpy()[0]                           # (8, 5, 5)
print(np.abs(conv2d_loop(x.numpy()[0], W, b, 2, 1) - y_pt).max())     # ~1e-7
print(np.abs(conv2d_im2col(x.numpy()[0], W, b, 2, 1) - y_pt).max())   # ~1e-7
print(sum(p.numel() for p in conv.parameters()))   # 224 = 8·3·3·3 + 8
```

### 9.2 Downsampling and receptive fields

**Downsampling** means making the spatial size of a feature map smaller, and the **receptive field** is the region of the input that one output position can "see". Together they determine how large a context the network can use.

A convolution with stride 2 or **pooling** halves the spatial size. A pooling layer has no parameters: it cuts the feature map into non-overlapping $$k \times k$$ small blocks (commonly $$k = 2$$) and outputs a single number per block; taking the maximum is called max pooling, and taking the average is called average pooling.

The size of the receptive field can be worked out layer by layer. Stacking $$L$$ convolutions of $$3 \times 3$$ with stride 1 gives a receptive field of $$2L + 1$$ (7 for 3 layers); after each downsampling, the receptive field of the following layers grows by a multiple (with 4 $$3 \times 3$$ convolutions of stride 2, the receptive field reaches 31). This is why a U-Net first downsamples and then upsamples: at the low-resolution layers, every position can see a wide context covering the whole image.

**Grouped convolution** (groups > 1) divides the channels into several groups, convolves within each group and does not connect different groups, so the number of parameters and the amount of computation shrink by the number of groups; with one channel per group it is a **depthwise convolution**, used heavily in lightweight networks such as MobileNet.

```python
# ---------- NumPy ----------
# x: (C, H, W_), H and W_ divisible by k; windows do not overlap (stride = k)
def maxpool2d(x, k=2):
    C, H, W_ = x.shape
    return x.reshape(C, H // k, k, W_ // k, k).max(axis=(2, 4))
def avgpool2d(x, k=2):
    C, H, W_ = x.shape
    return x.reshape(C, H // k, k, W_ // k, k).mean(axis=(2, 4))

# ---------- PyTorch ----------
x = torch.randn(1, 4, 8, 8)
# Output: 0
print(np.abs(maxpool2d(x.numpy()[0]) - F.max_pool2d(x, 2).numpy()[0]).max())
# Output: ~1e-8
print(np.abs(avgpool2d(x.numpy()[0]) - F.avg_pool2d(x, 2).numpy()[0]).max())
```

### 9.3 Transposed convolution

The decoder of a U-Net and the generators of VAEs and GANs all need to enlarge feature maps, and they commonly use the **transposed convolution** (also often called deconvolution, but it is not the inverse of convolution).

**What it is.** A convolution is a linear map: flatten the input feature map into a vector $$x$$ and the output into a vector $$y$$, and it can be written as the matrix multiplication $$y = Cx$$, where the matrix $$C$$ is made by arranging the weights of the convolution kernel by position (the im2col in [Section 9.1](#91-the-convolution-layer) is constructing it). A transposed convolution uses the transpose of this matrix: $$x' = C^\top y$$. If a convolution maps $$n \times n$$ to $$m \times m$$, the transposed convolution with the same parameters maps $$m \times m$$ back to $$n \times n$$. It restores only the **shape**, not the values: $$C^\top C \ne I$$. $$C^\top$$ is also exactly the operation used when a convolution computes its gradient with respect to the input, so transposed convolution = the backward pass of convolution.

**An intuitive way to do it.** With stride $$s$$, it amounts to first inserting $$s - 1$$ zeros between adjacent pixels of the input, then padding $$k - 1 - p$$ rings of 0 around the outside, and then doing an ordinary stride-1 convolution. So the stride of a transposed convolution means "how much to spread the input apart", and the larger the padding, the smaller the output, which is exactly the opposite of the meaning in an ordinary convolution [[6]](#ref-6). The output size is:

<span id="eq-22"></span>

$$
n_{\text{out}} = (n_{\text{in}} - 1)\,s - 2p + d(k - 1) + p_{\text{out}} + 1, \tag{22}
$$

where $$n_{\text{in}}$$ and $$n_{\text{out}}$$ are the input and output sizes of the transposed convolution; $$k$$, $$s$$, $$p$$, $$d$$ are the parameters of the corresponding ordinary convolution, with the same meaning as in [Eq. (21)](#eq-21); $$p_{\text{out}}$$ (`output_padding`) adds one extra row on one side of the output only, to resolve the size ambiguity when stride > 1 (several different input sizes give the same output size after a convolution).

| Input | $$k$$ | $$s$$ | $$p$$ | Output |
|---|---|---|---|---|
| 2×2 | 3 | 1 | 0 | 4×4 |
| 5×5 | 3 | 1 | 1 | 5×5 |
| 2×2 | 3 | 2 | 0 | 5×5 |
| 3×3 | 3 | 2 | 1 | 5×5 |
| 16×16 | 4 | 2 | 1 | 32×32 (the 2× upscaling most commonly used in U-Net and DCGAN) |

Animations of these combinations are in [[6]](#ref-6).

**NumPy implementation.** There is an equivalent view of transposed convolution that is easier to implement: each input pixel adds "its value × the whole kernel" onto a $$k \times k$$ region of the output, the regions of adjacent pixels are spaced $$s$$ apart, overlapping parts are added, and finally $$p$$ rings are cropped from each side of the output. This is exactly the reverse of the convolution's "each output collects a block of input":

```python
# ---------- NumPy: each input pixel adds "value × kernel" onto a k×k output region ----
# y: (C_out, h, w), W: (C_out, C_in, k, k), the same kernel as the corresponding convolution
def conv_transpose2d(y, W, s=1, pad=0):
    C_out, C_in, k, _ = W.shape
    _, h, w = y.shape
    full = np.zeros((C_in, (h - 1) * s + k, (w - 1) * s + k))
    for i in range(h):
        for j in range(w):
            patch = np.tensordot(y[:, i, j], W, axes=1)    # (C_in, k, k)
            full[:, s*i : s*i + k, s*j : s*j + k] += patch
    # padding is cropped from the output
    return full[:, pad : full.shape[1] - pad, pad : full.shape[2] - pad]

# ---------- PyTorch ----------
w = torch.randn(4, 3, 3, 3)
y = torch.randn(1, 4, 5, 5)
# (3, 9, 9): Eq. (22)
ref = F.conv_transpose2d(y, w, stride=2, padding=1).numpy()[0]
# Output: ~1e-6
print(np.abs(conv_transpose2d(y.numpy()[0], w.numpy(), 2, 1) - ref).max())

# ---------- Checkerboard: all-ones input, all-ones 3×3 kernel, stride 2 ----------
out = conv_transpose2d(np.ones((1, 4, 4)), np.ones((1, 1, 3, 3)), s=2)
print(out[0, 2:7, 2:7])                  # the interior values alternate between 1, 2 and 4
```

Next we verify that "transposed convolution is $$C^\top$$": for any $$x, y$$ we have $$\langle Cx, y\rangle = \langle x, C^\top y\rangle$$ ($$\langle a, b\rangle$$ is the inner product, that is, multiply elementwise and sum):

```python
w = torch.randn(4, 3, 3, 3)                               # kernel (C_out=4, C_in=3, 3, 3)
x, y = torch.randn(1, 3, 9, 9), torch.randn(1, 4, 5, 5)
lhs = (F.conv2d(x, w, stride=2, padding=1) * y).sum()     # <Cx, y>
rhs = (x * F.conv_transpose2d(y, w, stride=2, padding=1)).sum()   # <x, Cᵀy>
print(lhs, rhs)                                           # equal: transposed conv is Cᵀ
x_rec = F.conv_transpose2d(F.conv2d(x, w, stride=2, padding=1), w, stride=2, padding=1)
# shape restored to (1,3,9,9), values completely different
print(x_rec.shape, ((x_rec - x).norm() / x.norm()))
```

**Checkerboard artifacts** [[7]](#ref-7). When the kernel size is not divisible by the stride, different positions of the output are overlapped a different number of times: with an all-ones 3×3 kernel and stride 2 applied to an all-ones input, the interior values of the output alternate between 1, 2 and 4, forming a checkerboard. With kernel 4 and stride 2, every interior position is overlapped 4 times and the output is uniform. The network can learn to cancel this unevenness, but it is hard to eliminate completely, and a fine grid texture is often visible in generated images. Common remedies:

1. Make the kernel size divisible by the stride, for example $$k = 4, s = 2$$;
2. **Upsample by interpolation first, then apply an ordinary convolution** (nearest-neighbor or bilinear upscaling + a 3×3 convolution). The U-Net and the VAE decoder of Stable Diffusion both take this approach (see [the overview of the full pipeline in the Stable Diffusion post](/deep-learning/en/stable-diffusion/)).

<figure>
<img src="/deep-learning/assets/nn-basics/checkerboard-en.png" alt="Results of three upsampling methods applied to an all-ones input">
<figcaption>Three kinds of 2× upsampling applied to a 6×6 all-ones input (darker color means larger value). The transposed convolution with k=3, s=2 shows a checkerboard alternating between 1, 2 and 4; k=4, s=2 is uniform in the interior; nearest-neighbor upscaling followed by a 3×3 convolution is also uniform, with differences only at the edges because of the padding.</figcaption>
</figure>

## 10. Residual connections

A **residual connection** (also called a skip connection) adds the input of a module directly to its output. It is the key to training very deep networks, and all the U-Nets and Transformers later on are stacked from modules with residual connections. This section explains why it works, and compares deep networks with and without residual connections and normalization in a small experiment.

A **residual block** lets a layer learn "how much to add to the input" rather than "what the output is" [[8]](#ref-8):

<span id="eq-23"></span>

$$
y = x + F(x). \tag{23}
$$

Here $$x$$ is the input of the module, $$F$$ is the residual branch (for example two convolutions or an MLP), $$F(x)$$ must have the same shape as $$x$$ for the two to be added, and $$y$$ is the output of the module.

Differentiating with respect to the input gives

<span id="eq-24"></span>

$$
\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x}. \tag{24}
$$

Here $$\partial F/\partial x$$ is the Jacobian matrix of the branch $$F$$, and $$I$$ is the identity matrix (1 on the diagonal and 0 elsewhere, which leaves any vector unchanged), corresponding to the derivative of the shortcut $$y = x$$. Even if the gradient of $$F$$ is very small, the identity term $$I$$ guarantees that the gradient is passed back to the earlier layers intact, and the gradient no longer vanishes as products accumulate with depth. From another angle: if an extra layer is useless, it only needs to learn $$F = 0$$, so making the network deeper does not make it worse. ResNet used it to train networks of 152 layers; all the U-Nets and Transformers afterward are stacked from residual blocks.

The ResBlock in a diffusion U-Net is usually written as "normalization → activation → convolution" twice, plus the input; when the input and output have different numbers of channels, the shortcut branch uses a 1×1 convolution to align the channels ([the DDPM post, Section 6.3](/deep-learning/en/ddpm-from-scratch/#63-residual-block-conditioned-on-time-timeresblock)).

**A small experiment: depth, residuals and normalization.** Again on the spiral data, we compare three kinds of MLP: plain stacking (plain), a residual on every layer (residual), and residuals with a LayerNorm before each branch (pre-norm, the standard form in Transformers). Width 64, trained with Adam for 1500 steps.

| Network | Depth | Gradient norm of the first layer at initialization | Final training loss | Validation accuracy |
|---|---|---|---|---|
| plain | 4 | 1.6e-3 | 0.044 | 0.988 |
| plain | 32 | **2.2e-14** | 1.098 | **0.313** |
| residual | 4 | 0.13 | 0.014 | 0.987 |
| residual | 32 | **59.9** | 0.063 | 0.988 |
| residual + LayerNorm | 4 | 0.13 | 0.012 | 0.988 |
| residual + LayerNorm | 32 | 0.66 | 0.049 | 0.986 |

<figure>
<img src="/deep-learning/assets/nn-basics/depth-residual-en.png" alt="Training loss of three architectures at 32 layers" style="max-width:620px">
<figcaption>At 32 layers, the gradient of the plain MLP has already vanished at initialization (first-layer gradient 2e-14), the loss stalls at ln 3 ≈ 1.10, and the accuracy equals random guessing; with residuals it can be trained, but the initial gradient and loss are both very large (the loss starts at about 150); adding LayerNorm brings the initial gradient and loss back to a normal range.</figcaption>
</figure>

Residuals solve "gradients cannot get back", but the output of every layer is added directly to the main path, so after 32 layers are stacked the values keep growing; normalization pulls the input of each branch back to a fixed scale, and only with the two together is the network stable at any depth.

## 11. Normalization

A **normalization layer** readjusts the activations of each layer to a fixed mean and variance, which keeps the values from growing or shrinking as they are passed through the layers, makes training more stable, and allows larger learning rates. This section compares four commonly used kinds of normalization, and then introduces conditional normalization, which lets conditioning information control every layer of the network.

### 11.1 Four kinds of normalization

A normalization layer subtracts the mean from a set of numbers, divides by the standard deviation, then multiplies by a learnable scale $$\gamma$$ and adds a learnable shift $$\beta$$:

<span id="eq-25"></span>

$$
\hat x = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma\,\hat x + \beta. \tag{25}
$$

Here $$x$$ is one of the numbers in the set over which the statistics are computed; $$\mu$$ and $$\sigma^2$$ are the mean and variance of this set; $$\epsilon$$ is a small constant that prevents division by 0 (commonly 1e-5); $$\hat x$$ is the standardized value, and the set now has mean 0 and variance 1; $$\gamma$$ and $$\beta$$ are learnable parameters (one each per channel or per feature dimension, initially 1 and 0), which let the network readjust the scale and offset when needed. This $$\beta$$ has nothing to do with Adam's $$\beta_1, \beta_2$$.

The different normalization methods differ only in **which dimensions the statistics $$\mu$$ and $$\sigma^2$$ are computed over** [[9]](#ref-9):

| Method | Statistics range for images `(B, C, H, W)` | For sequences `(B, N, D)` | Depends on batch | Used mainly in |
|---|---|---|---|---|
| BatchNorm | Each channel, across `B, H, W` | — | Yes | Traditional CNNs, DCGAN |
| LayerNorm | Each sample, across `C, H, W` | Each token, across `D` | No | Transformer, DiT |
| GroupNorm | Each group of channels of each sample, across `C/G, H, W` | — | No | U-Net and VAE of diffusion models |
| RMSNorm | — | Each token, only divide by the root mean square, no mean subtraction | No | LLMs such as LLaMA, QK normalization in SD3 |

The interactive figure below draws the "statistics range" column of the table, and adds InstanceNorm (statistics computed separately for each channel of each sample). You can look at them side by side: LayerNorm and InstanceNorm are the special cases of GroupNorm with $$G = 1$$ and $$G = C$$ respectively, and only BatchNorm has a set of statistics that spans different samples.

<figure class="viz-figure">
<div class="viz" data-viz="norm"><p class="viz-fallback">This is an interactive figure comparing the statistics ranges of four normalization methods; JavaScript must be enabled to display it. See the table above for the statistics ranges.</p></div>
<figcaption>The statistics ranges of four normalization methods: each small square matrix is one sample (rows are channels, columns are the flattened H·W positions), and cells of the same color share one mean and variance. Switch the method, and drag the sliders to change B, C, H, W and the number of GroupNorm groups; hover over or click a cell to highlight the elements that are normalized together with it, and the distribution of this set of numbers before and after normalization is shown below. The values are randomly generated examples.</figcaption>
</figure>

**The train / eval difference of BatchNorm.** During training it uses the statistics of the current batch and also maintains a moving average `running_mean` / `running_var`; after `eval()` it uses the moving-average values instead. So BatchNorm has inaccurate statistics when the batch is very small, and its behavior in training and inference is inconsistent. In the extreme case where only a single value per channel takes part in the statistics (for example when the input of `BatchNorm1d` is `(1, C)`), training mode raises an error directly; `BatchNorm2d` with $$B = 1$$ can still use $$H \times W$$ values for the statistics and can run, but the statistics come from a single image. The batches of diffusion models are often small, and every image has a different noise level, so mixing them for statistics is meaningless; this is why the U-Net uses GroupNorm (usually with 32 groups), which does not depend on the batch.

**RMSNorm** drops the step of subtracting the mean and divides only by the root mean square (for its motivation, numerical details and implementation in Llama see [the Llama post, Section 4](/deep-learning/gpt2-to-llama/#4-rmsnorm)):

<span id="eq-26"></span>

$$
y = \gamma\,\frac{x}{\sqrt{\frac1D\sum_{i=1}^{D} x_i^2 + \epsilon}}. \tag{26}
$$

Here $$x \in \mathbb{R}^D$$ is the feature vector of one token, $$x_i$$ is its $$i$$-th dimension, $$D$$ is the feature dimension, and the denominator is the root mean square (the square root of the mean of the squares of the dimensions); $$\gamma \in \mathbb{R}^D$$ is a learnable scale, multiplied elementwise; there is no $$\beta$$. It is cheaper to compute, and works about as well as LayerNorm.

```python
x = torch.randn(8, 6, 5, 5) * 3 + 1
def norm(x, dims):                                        # standardize over dims
    return (x - x.mean(dims, keepdim=True)) / (x.var(dims, unbiased=False, keepdim=True)
                                               + 1e-5).sqrt()
print((norm(x, (0, 2, 3)) - nn.BatchNorm2d(6)(x)).abs().max())  # BN: across B,H,W
# LN
print((norm(x, (1, 2, 3)) - nn.LayerNorm([6, 5, 5],
                                         elementwise_affine=False)(x)).abs().max())
g = norm(x.view(8, 2, 3, 5, 5), (2, 3, 4)).view_as(x)  # GN: 2 groups, 3 channels each
print((g - nn.GroupNorm(2, 6, affine=False)(x)).abs().max())
t = torch.randn(2, 7, 16)
print((t / t.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
       - nn.RMSNorm(16, eps=1e-6, elementwise_affine=False)(t)).abs().max())     # RMSNorm
```

### 11.2 Conditional normalization

**Conditional normalization** is a variant of the normalization layer: $$\gamma$$ and $$\beta$$ are changed from fixed parameters to **values computed from a condition $$c$$** (usually with a small MLP), which lets the condition (time step, class, style and so on) control every layer of the network:

<span id="eq-27"></span>

$$
y = \gamma(c)\,\hat x + \beta(c). \tag{27}
$$

Here $$\hat x$$ is the standardized value from [Eq. (25)](#eq-25), $$c$$ is the condition vector (such as the embedding of the time step), and $$\gamma(c)$$ and $$\beta(c)$$ are the scale and shift computed from $$c$$ by a small network, and can differ for every sample.

This trick appears again and again in generative models: AdaIN for style transfer, StyleGAN ($$c$$ is the style vector), time-step injection in the diffusion U-Net (some implementations use the time embedding to generate the scale and shift after GroupNorm), and adaLN in [the DiT post](/deep-learning/en/dit/) ($$c$$ is the time and class embedding; see [the DiT post, Section 5.3](/deep-learning/en/dit/#53-adaln-letting-the-condition-control-each-layers-normalization)).

## 12. Encoder-decoder structures

An **encoder-decoder** structure first compresses the input into a smaller intermediate representation, and then recovers the output from it. This section introduces the simplest AutoEncoder (and its relation to PCA), and the U-Net, the classic backbone of diffusion models.

### 12.1 AutoEncoder

An **autoencoder** (AutoEncoder) is a network that learns to "compress first, then restore" its own input. It consists of an encoder $$z = f_\phi(x)$$ and a decoder $$\hat x = g_\theta(z)$$, and its training objective is to reconstruct the input:

<span id="eq-28"></span>

$$
\mathcal{L} = \lVert x - g_\theta(f_\phi(x))\rVert^2. \tag{28}
$$

Here $$x$$ is the input (for example the flattened vector of an image), $$f_\phi$$ is the encoder, and the subscript $$\phi$$ denotes its parameters; $$z$$ is the code, also called the latent; $$g_\theta$$ is the decoder, with parameters $$\theta$$; $$\hat x$$ is the reconstruction; $$\lVert\cdot\rVert^2$$ is the sum of the squared differences of the components. The dimension of the middle $$z$$ is much smaller than that of $$x$$, so the network is forced to learn a compressed representation of the data. It needs no labels, and is a form of unsupervised learning.

**Relation to PCA.** **PCA** (principal component analysis) is a classic linear dimensionality reduction method: it finds the $$k$$ mutually orthogonal directions (principal components) along which the data has the largest variance and projects the data onto them, and it can be computed directly with the singular value decomposition (SVD, see [the math foundations post, Section 12.4](/deep-learning/en/math-foundation/#124-svd-and-low-rank-approximation)) of a matrix. When the encoder and decoder are both **linear layers without activation functions** and the loss is MSE, the subspace spanned by the optimal solution of the autoencoder is the first $$k$$ principal components of PCA, and the reconstruction error is the same as PCA's. With nonlinearity added, the autoencoder can learn curved low-dimensional structure, which PCA cannot.

```python
# 20-dimensional data with intrinsic dimension 3
Z = torch.randn(4000, 3); X = Z @ torch.randn(3, 20) + 0.05 * torch.randn(4000, 20)
X = X - X.mean(0)
_, _, Vh = torch.linalg.svd(X, full_matrices=False)
k = 2
pca_err = ((X - X @ Vh[:k].T @ Vh[:k]) ** 2).mean()
enc, dec = nn.Linear(20, k, bias=False), nn.Linear(k, 20, bias=False)
opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=1e-2)
for _ in range(3000):
    loss = ((dec(enc(X)) - X) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
# the two are almost equal (in the experiment, k=2: 0.5034 vs 0.5035; k=3: 0.00211 vs 0.00214)
print(pca_err, loss)
```

An ordinary autoencoder does not constrain the distribution of the latent, and decoding an arbitrary $$z$$ often does not give a plausible image, so it cannot be used directly for generation; for the reason and an example see [the generative models overview, Section 5.4](/deep-learning/en/generative-models/#54-why-a-plain-autoencoder-cannot-generate-directly). [The VAE post](/deep-learning/en/generative-models-1-vae/) adds the constraint that $$z$$ should be close to a standard Gaussian, which solves this problem; [the LDM post](/deep-learning/en/latent-diffusion/) instead first trains an autoencoder for compression, and then trains a diffusion model in the $$z$$ space.

### 12.2 U-Net

A U-Net [[11]](#ref-11) is an encoder-decoder with added **skip connections**: the feature map at each resolution of the encoder is directly concatenated (`torch.cat` along the channel dimension) onto the decoder at the same resolution.

- The encoder downsamples step by step, the receptive field grows, and it captures global information;
- The decoder upsamples step by step and restores the resolution;
- The skip connections send the high-resolution details of the encoder directly to the decoder, so they do not all have to squeeze through the low-resolution bottleneck.

The output has the same size as the input, and every pixel depends on both local detail and global context, which is exactly what "predicting noise pixel by pixel" needs, so the U-Net became the standard backbone of diffusion models (until [the DiT post](/deep-learning/en/dit/) replaced it with a Transformer).

<figure class="ddpm-fig">
<svg viewBox="0 0 760 250" role="img" aria-label="Structure of a two-level U-Net: encoder downsampling, decoder upsampling, skip connection">
  <defs><marker id="ua" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker>
  <marker id="ub" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#e0662b"/></marker></defs>
  <rect x="20" y="40" width="110" height="46" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="75" y="60" text-anchor="middle">e1: conv</text><text x="75" y="77" text-anchor="middle" class="sm">(B, c, 28, 28)</text>
  <rect x="170" y="150" width="120" height="46" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="230" y="170" text-anchor="middle">e2: stride-2 conv</text><text x="230" y="187" text-anchor="middle" class="sm">(B, 2c, 14, 14)</text>
  <rect x="320" y="150" width="120" height="46" rx="6" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="380" y="170" text-anchor="middle">mid: conv</text><text x="380" y="187" text-anchor="middle" class="sm">(B, 2c, 14, 14)</text>
  <rect x="470" y="150" width="120" height="46" rx="6" fill="#fff4ec" stroke="#e0662b"/>
  <text x="530" y="170" text-anchor="middle">up: transp. conv</text><text x="530" y="187" text-anchor="middle" class="sm">(B, c, 28, 28)</text>
  <rect x="610" y="40" width="130" height="46" rx="6" fill="#fff4ec" stroke="#e0662b"/>
  <text x="675" y="60" text-anchor="middle">concat + conv → out</text><text x="675" y="77" text-anchor="middle" class="sm">(B, 1, 28, 28)</text>
  <g stroke="#667085" stroke-width="1.4" fill="none" marker-end="url(#ua)">
    <path d="M100,86 L190,148"/><line x1="290" y1="173" x2="318" y2="173"/><line x1="440" y1="173" x2="468" y2="173"/><path d="M560,150 L650,88"/>
  </g>
  <path d="M130,58 L606,58" stroke="#e0662b" stroke-width="1.6" stroke-dasharray="6 4" fill="none" marker-end="url(#ub)"/>
  <text x="368" y="48" text-anchor="middle" class="sm">Skip connection: e1 output concatenated into the decoder (torch.cat, channel dim)</text>
  <text x="140" y="232" class="sm">Encoder: halve resolution, double channels</text>
  <text x="470" y="232" class="sm">Decoder: double resolution, halve channels</text>
</svg>
<figcaption>A two-level U-Net. The U-Net of a diffusion model also injects the time embedding in every ResBlock, and adds attention at the low-resolution layers.</figcaption>
</figure>

```python
class TinyUNet(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        self.e1  = nn.Sequential(nn.Conv2d(1, c, 3, padding=1), nn.GroupNorm(4, c),
                                 nn.SiLU())
        self.e2  = nn.Sequential(nn.Conv2d(c, 2*c, 3, stride=2, padding=1),
                                 nn.GroupNorm(8, 2*c), nn.SiLU())
        self.mid = nn.Sequential(nn.Conv2d(2*c, 2*c, 3, padding=1), nn.GroupNorm(8, 2*c),
                                 nn.SiLU())
        # k=4, s=2: no checkerboard
        self.up  = nn.ConvTranspose2d(2*c, c, 4, stride=2, padding=1)
        self.d1  = nn.Sequential(nn.Conv2d(2*c, c, 3, padding=1), nn.GroupNorm(4, c),
                                 nn.SiLU())
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):                   # x: (B, 1, 28, 28)
        h1 = self.e1(x)                     # (B, c, 28, 28)
        h = self.mid(self.e2(h1))           # (B, 2c, 14, 14)
        h = self.up(h)                      # (B, c, 28, 28)
        h = torch.cat([h, h1], dim=1)       # skip connection: (B, 2c, 28, 28)
        return self.out(self.d1(h))         # (B, 1, 28, 28)

print(TinyUNet()(torch.randn(2, 1, 28, 28)).shape)   # torch.Size([2, 1, 28, 28])
```

The full version with time embeddings and attention is in [the DDPM post, Section 6](/deep-learning/en/ddpm-from-scratch/#6-the-noise-prediction-network), and the real U-Net of Stable Diffusion 1.5 is in [the Stable Diffusion post, Section 6](/deep-learning/en/stable-diffusion/#6-u-net-the-denoising-network-with-time-and-text-conditions) and [Section 7](/deep-learning/en/stable-diffusion/#7-the-exact-sd-15-u-net-module-by-module).

## 13. Sequences and embeddings

Discrete inputs such as text tokens and class labels must first be turned into vectors before they can be fed into a network; sequence data also needs a structure that can handle arbitrary lengths. This section introduces the Embedding, and the RNN, the standard way to process sequences before the Transformer.

### 13.1 Embedding

An **Embedding** maps every discrete id to a learnable vector. `nn.Embedding(V, D)` is a table of size $$V \times D$$: given an integer id, it outputs the corresponding row. It is equivalent to "a one-hot vector times the weight matrix", just without actually constructing the one-hot:

<span id="eq-29"></span>

$$
\operatorname{Embedding}(i) = \text{onehot}(i)^\top W = W_{i,:}. \tag{29}
$$

Here $$i \in \{0, \dots, V-1\}$$ is the input id, $$V$$ is the total number of ids (for example the vocabulary size), and $$D$$ is the vector dimension; $$W \in \mathbb{R}^{V \times D}$$ is the learnable embedding table; $$\text{onehot}(i)$$ is a vector of length $$V$$ whose entry $$i$$ is 1; $$W_{i,:}$$ denotes row $$i$$ of $$W$$. A one-hot vector times a matrix just picks out that row.

Text tokens and the class labels of diffusion models are both first turned into vectors by an Embedding.

```python
# ---------- NumPy ----------
V, D = 10, 4
W = np.random.randn(V, D)                # embedding table: row i is the vector for id = i
ids = np.array([3, 7, 3])
onehot = np.eye(V)[ids]                  # (3, V)
print(np.abs(W[ids] - onehot @ W).max()) # 0: lookup = one-hot times a matrix, Eq. (29)

# ---------- PyTorch ----------
emb = nn.Embedding(V, D)
emb.weight.data = torch.from_numpy(W)
# Output: 0
print(np.abs(emb(torch.from_numpy(ids)).detach().numpy() - W[ids]).max())
```

### 13.2 RNN

A **recurrent neural network** (RNN) processes a sequence time step by time step, and uses a **hidden state** $$h_t$$ to remember what it has seen so far. At each step it computes a new hidden state from the current input and the previous hidden state:

<span id="eq-30"></span>

$$
h_t = \tanh(W_{ih}x_t + W_{hh}h_{t-1} + b). \tag{30}
$$

Here $$t = 1, 2, \dots, T$$ is the time step (the position in the sequence) and $$T$$ is the sequence length; $$x_t \in \mathbb{R}^{d_x}$$ is the input at step $$t$$ (such as the embedding of a word); $$h_t \in \mathbb{R}^{d_h}$$ is the hidden state at step $$t$$, with $$h_0 = 0$$; $$W_{ih} \in \mathbb{R}^{d_h \times d_x}$$ maps the input to the hidden-state space (the subscript ih means input→hidden), and $$W_{hh} \in \mathbb{R}^{d_h \times d_h}$$ maps the previous hidden state over (hidden→hidden); $$b$$ is the bias; tanh limits the result to (−1, 1).

All time steps share the same set of weights. It has two problems: it must be computed step by step and cannot be parallelized; and information has to go through a product over many steps to reach distant positions, so gradients tend to vanish and long-range dependencies are learned poorly (LSTM and GRU alleviate this with gating). The Transformer lets any two positions interact directly through attention, solving both problems at once; see [the Transformer post, Section 1](/deep-learning/en/transformer-study/#1-background-from-rnn-seq2seq-to-attention).

```python
# ---------- NumPy ----------
# xs: (T, d_x), W_ih: (d_h, d_x), W_hh: (d_h, d_h)
def rnn_forward(xs, W_ih, W_hh, b_ih, b_hh):
    h = np.zeros(W_hh.shape[0])                  # h_0 = 0
    hs = []
    for x_t in xs:                               # one time step at a time, must be serial
        # Eq. (30); PyTorch has two biases, b = b_ih + b_hh
        h = np.tanh(W_ih @ x_t + b_ih + W_hh @ h + b_hh)
        hs.append(h)
    return np.stack(hs)                          # (T, d_h): the hidden state at every step

# ---------- PyTorch ----------
rnn, seq = nn.RNN(4, 5, batch_first=True), torch.randn(1, 6, 4)
# out: (1, 6, 5) hidden state at every step, h_last: (1, 1, 5)
out, h_last = rnn(seq)
P = [p.detach().numpy() for p in
     (rnn.weight_ih_l0, rnn.weight_hh_l0, rnn.bias_ih_l0, rnn.bias_hh_l0)]
ours = rnn_forward(seq.numpy()[0], *P)
print(np.abs(ours - out.detach().numpy()[0]).max())   # ~1e-7
```

## 14. A complete training loop

The previous sections introduced the model, the loss, backpropagation and the optimizer separately; this section assembles them into a training loop. We first write a minimal training loop in NumPy and in PyTorch and compare them step by step, and then give the complete template shared by the experiment code on this site.

### 14.1 A minimal training loop: NumPy and PyTorch side by side

Every training loop is the same four steps, repeated many times:

1. **Forward**: compute the prediction and the loss with the current parameters;
2. **Backward**: compute the gradient of the loss with respect to every parameter ([Section 5](#5-backpropagation-and-autograd));
3. **Update**: the optimizer updates the parameters with the gradient ([Section 7](#7-optimizers-and-learning-rates));
4. **Zero**: zero the gradients to prepare for the next step (the NumPy version recomputes the gradients at every step and does not need this; PyTorch gradients accumulate and must be zeroed).

Below we train a two-layer MLP (hidden width 64, Kaiming initialization) on a three-class two-dimensional spiral dataset [[12]](#ref-12). To make the two sides comparable step by step, every step uses all 300 samples (full-batch gradient descent), the learning rate is fixed at 0.5, and we train for 3000 steps. The NumPy version writes backpropagation and the SGD update by hand; the PyTorch version starts from exactly the same initial parameters and leaves the backward pass and the update to `loss.backward()` and `torch.optim.SGD`:

```python
# ---------- Data: three two-dimensional spiral classes, 100 points each ----------
def make_spiral(n=100, K=3, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for k in range(K):
        r = np.linspace(0.05, 1, n)                                   # radius
        # angle + noise
        t = np.linspace(4 * k, 4 * (k + 1), n) + 0.2 * rng.standard_normal(n)
        X.append(np.stack([r * np.sin(t), r * np.cos(t)], axis=1))
        y.append(np.full(n, k))
    return np.concatenate(X), np.concatenate(y)

X, y = make_spiral()                              # X: (300, 2), y: (300,)
rng = np.random.default_rng(1)
H, lr, steps = 64, 0.5, 3000
# Kaiming initialization: weight variance 2/d_in
init = [rng.standard_normal((2, H)) * np.sqrt(2 / 2), np.zeros(H),
        rng.standard_normal((H, 3)) * np.sqrt(2 / H), np.zeros(3)]

# ---------- NumPy: forward → loss → hand-written backward → SGD update ----------
W1, b1, W2, b2 = [a.copy() for a in init]
losses_np = []
for step in range(steps):
    h_pre = X @ W1 + b1                           # forward
    h = np.maximum(0, h_pre)
    z = h @ W2 + b2
    p = softmax(z)
    losses_np.append(-np.log(p[np.arange(len(y)), y]).mean())   # cross-entropy
    # backward (the table in Section 5.1)
    dz = p.copy(); dz[np.arange(len(y)), y] -= 1; dz /= len(y)
    dh_pre = (dz @ W2.T) * (h_pre > 0)
    grads = [X.T @ dh_pre, dh_pre.sum(0), h.T @ dz, dz.sum(0)]
    for param, g in zip((W1, b1, W2, b2), grads):
        # SGD: θ ← θ - η g, modified in place
        param -= lr * g
acc_np = (z.argmax(1) == y).mean()

# ---------- PyTorch: same initial values and steps; framework does backward/update -----
Xt, yt = torch.tensor(X), torch.tensor(y)
params = [torch.tensor(a, requires_grad=True) for a in init]
opt = torch.optim.SGD(params, lr=lr)
losses_pt = []
for step in range(steps):
    z_t = (Xt @ params[0] + params[1]).relu() @ params[2] + params[3]
    loss = F.cross_entropy(z_t, yt)
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses_pt.append(loss.item())
acc_pt = (z_t.argmax(1) == yt).float().mean().item()

# Output: 1.244 (close to ln 3 ≈ 1.10), 0.012, 1.0
print(losses_np[0], losses_np[-1], acc_np)
# Output: the two loss curves are identical step by step
print(max(abs(a - b) for a, b in zip(losses_np, losses_pt)), acc_pt)
```

The two loss curves are the same at every step (the difference is on the order of $$10^{-16}$$, which is floating-point rounding), and the final training accuracy is 100% for both. The initial loss is 1.244, close to $$\ln 3 \approx 1.10$$ (the cross-entropy when the three classes are equally likely). The initial logits are not exactly 0 and the prediction is not strictly equiprobable, so it is slightly higher than $$\ln 3$$, but not by much, which shows that the initialization is reasonable. In real training, each step draws only a random mini-batch, and evaluation on a validation set is needed; these are all in the complete template below.

### 14.2 A full training-loop template

Below is the skeleton shared by the experiment code in all the posts on this site. Compared with the minimal loop above, it adds mini-batch data loading, a random seed, AdamW, a learning-rate schedule, gradient clipping, EMA, periodic evaluation and checkpoint saving (saving the model and optimizer state to a file, so that training can resume from there after an interruption).

```python
import copy, math, torch, torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available()
                                                   else "cpu")

model = MyModel().to(device)
ema = copy.deepcopy(model).eval().requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
total, warm = 10_000, 500
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm
                   else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))

step = 0
while step < total:
    model.train()                                   # dropout and BN enter training mode
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)             # gradients accumulate: zero every step
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():                       # EMA update
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
        step += 1
        if step % 1000 == 0:
            model.eval()                            # evaluation: eval mode + no_grad
            with torch.no_grad():
                acc = sum((ema(xv.to(device)).argmax(-1) == yv.to(device)).sum().item()
                          for xv, yv in val_loader) / len(val_loader.dataset)
            print(step, loss.item(), acc)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                        "opt": opt.state_dict(), "step": step}, "ckpt.pt")
            model.train()
        if step >= total:
            break
```

A few places where mistakes are easy to make:

- Forgetting `opt.zero_grad()`: gradients accumulate across steps, which is like a learning rate that keeps growing.
- Forgetting `model.eval()` at evaluation: dropout still drops values randomly and BatchNorm uses statistics of the evaluation data, so the results are low and unstable.
- Tensors and the model on different devices (`cuda` / `mps` / `cpu`) raise an error directly; inconsistent data types (a `float64` numpy array becomes `float64` after conversion to a tensor) also raise an error or silently slow things down.
- Whether the scheduler's `step()` is called once per training step or once per epoch must match the definition of the schedule function.
- If the checkpoint saves only `model.state_dict()` and not the optimizer state, then when training resumes Adam's $$m, v$$ start from 0, which is like warming up again.

For multi-GPU training, mixed precision and gradient accumulation see [the large-scale training post](/deep-learning/large-scale-training/).

### 14.3 Code checks

The `assert` statements below check a few behaviors from the previous sections that are the easiest to get wrong, and print `ok` when run. The numerical results and figures of the whole post can be reproduced with `code/foundations/nn_checks.py` and `code/foundations/nn_numpy.py` in the repository.

```python
import torch, torch.nn as nn, torch.nn.functional as F
# 1) cross-entropy takes logits
lg, y = torch.randn(4, 5), torch.randint(0, 5, (4,))
assert torch.allclose(F.cross_entropy(lg, y), -lg.log_softmax(-1)[range(4), y].mean())
# 2) a transposed convolution with k=4, s=2, p=1 doubles the size
assert nn.ConvTranspose2d(1, 1, 4, 2, 1)(torch.zeros(1, 1, 16, 16)).shape[-1] == 32
# 3) dropout is the identity map in eval mode
d = nn.Dropout(0.5).eval(); x = torch.randn(10)
assert torch.equal(d(x), x)
# 4) GroupNorm does not depend on the batch: a sample alone and inside a batch agree
gn, xb = nn.GroupNorm(2, 4), torch.randn(3, 4, 5, 5)
assert torch.allclose(gn(xb)[:1], gn(xb[:1]), atol=1e-6)
print("ok")
```

## 15. Summary

| Topic | Key points | In PyTorch |
|---|---|---|
| Linear layer | $$y = xW^\top + b$$, acts only on the last dimension | `nn.Linear(d_in, d_out)`, weight shape `(d_out, d_in)` |
| Activation functions | Without them many layers equal one; diffusion uses SiLU, Transformers use GELU / SwiGLU | `F.silu`, `F.gelu` |
| Classification loss | softmax + cross-entropy = negative log probability of the correct class | `F.cross_entropy(logits, y)`, pass logits |
| Binary classification loss | sigmoid + BCE | `F.binary_cross_entropy_with_logits` |
| Backpropagation | The chain rule; the gradient of softmax + cross-entropy is $$p - \text{onehot}(y)$$; check with finite differences | `loss.backward()`, `opt.zero_grad()` |
| Initialization | Preserve the variance across layers; zero the last layer of a new branch | Kaiming by default; `nn.init.zeros_` |
| Optimizer | AdamW: adaptive step size + decoupled weight decay | `torch.optim.AdamW` |
| Learning rate | warmup + cosine | `LambdaLR` |
| EMA | Moving average of the parameters, used by diffusion models for sampling | See [Section 7.3](#73-ema-a-moving-average-of-the-parameters) |
| Overfitting | Low training error, high validation error; choose the regularization strength on the validation set | Split into training / validation sets |
| Regularization | L2 (= weight decay for SGD), L1, dropout, data augmentation, early stopping | `weight_decay=`, `nn.Dropout`; `model.eval()` turns dropout off |
| Convolution | Local connectivity + weight sharing; size formula | `nn.Conv2d` |
| Transposed convolution | The transpose of the convolution matrix, not an inverse; watch for checkerboards | `nn.ConvTranspose2d(k=4, s=2, p=1)` or interpolation + convolution |
| Residual | $$y = x + F(x)$$, gradients have an identity path | Written in `forward` |
| Normalization | BN is across the batch; LN / GN / RMSNorm do not depend on the batch | `nn.GroupNorm`, `nn.LayerNorm`, `nn.RMSNorm` |
| U-Net | Encoder + decoder + skip concatenation | `torch.cat([h, skip], dim=1)` |
| Embedding | One-hot times a matrix = a lookup | `nn.Embedding` |

## 16. Self-check

1. What kind of function can a network represent if no activation function is added between two linear layers? Why?
2. Should `F.cross_entropy` be given the probabilities after softmax, or the logits? What happens if the wrong one is passed?
3. What is the gradient of softmax plus cross-entropy with respect to the logits? In the worked example at the end of Section 5.1, why is the gradient of the loss with respect to $$w$$ equal to $$-8$$ at $$w = 0.5$$?
4. If `loss.backward()` is called twice in a row without zeroing, what is in `.grad`? Why does the training loop need `zero_grad()` at every step?
5. What activation functions suit a weight variance of $$1/d_{\text{in}}$$ and of $$2/d_{\text{in}}$$, respectively? What happens if all layers are initialized to 0?
6. What is the difference between the momentum buffer $$m$$ in Eq. (14) and Adam's first moment?
7. Why are L2 regularization and weight decay equivalent for SGD? Why are they not equivalent for Adam?
8. Why does dropout divide the kept values by $$1 - p$$ during training? What does it do at inference?
9. A convolution with stride 2, $$k = 3$$, $$p = 1$$ is applied to a $$32 \times 32$$ input. What is the output size? Why does a transposed convolution with $$k = 3$$, $$s = 2$$ produce checkerboard artifacts?
10. Why can a residual connection let the gradient of a deep network flow back? Why is the initial loss of a 32-layer residual network without normalization so large?
11. Over which dimensions do BatchNorm and GroupNorm compute the mean and variance? Why does the U-Net of diffusion models use GroupNorm?
12. What is the relation between an ordinary AutoEncoder and PCA? Why can it not be used directly for generation?

<details markdown="1">
<summary>Answers</summary>

1. Only linear (affine) functions: $$(xW_1)W_2 = x(W_1W_2)$$, and many linear layers are equivalent to one (Section 3.2).
2. Pass logits; the function does a numerically stable log-softmax internally. If you apply softmax first and then pass the result in, it amounts to applying softmax twice, and both the loss and the gradient are wrong, with no error raised.
3. The gradient is $$(\operatorname{softmax}(z) - \text{onehot}(y))/B$$ (Section 5.1). In the worked example at the end of Section 5.1, $$\partial\mathcal{L}/\partial w = 2(wx - y)x = 2 \times (1 - 3) \times 2 = -8$$.
4. The sum of the two gradients, because `.grad` accumulates. Without zeroing, the gradient at every step has all the previous steps' gradients added in, and both the direction and the size of the update are wrong (Section 5.2).
5. A variance on the order of $$1/d_{\text{in}}$$ (Xavier) suits tanh, sigmoid and linear layers; $$2/d_{\text{in}}$$ (Kaiming) suits ReLU, because ReLU zeroes half of the values and halves the variance. When everything is initialized to 0, the neurons of the same layer get exactly the same gradient and stay identical forever, so symmetry cannot be broken (Section 6).
6. Eq. (14) has no $$1 - \beta$$ factor and is a decayed accumulation, which tends to $$g/(1 - \beta)$$ when the gradient is constant; Adam's first moment is an exponential moving average, which tends to $$g$$. The two differ only by the constant factor $$1/(1 - \beta)$$ (Section 7.1).
7. For SGD, L2 regularization makes the gradient gain $$\lambda\theta$$, and one update step equals first multiplying the parameters by $$1 - \eta\lambda$$ and then taking the gradient step, which is exactly weight decay. Adam divides the $$\lambda\theta$$ added to the gradient by $$\sqrt{\hat v}$$ together with the gradient, so parameters with large gradients are decayed less, which is why AdamW does weight decay separately (Section 8.2).
8. To keep the expectation of the output unchanged: $$\mathbb{E}[h'_i] = (1 - p) \cdot h_i/(1 - p) = h_i$$. At inference it is the identity map and needs no further scaling (Section 8.3).
9. $$\lfloor(32 + 2 - 2 - 1)/2\rfloor + 1 = 16$$. With a transposed convolution of $$k = 3$$, $$s = 2$$, the kernel size is not divisible by the stride, so different positions of the output are overlapped a different number of times (alternating 1, 2, 4), forming a checkerboard (Section 9.3).
10. The Jacobian of a residual block is $$I + \partial F/\partial x$$, and the identity term lets the gradient flow back to the earlier layers intact. Without normalization, the output of every layer is added directly to the main path, the values keep growing after 32 layers are stacked, the logits become very large, and the initial loss is about 150 (Section 10).
11. BatchNorm computes statistics for each channel across $$B, H, W$$; GroupNorm computes them for each group of channels of each sample across $$C/G, H, W$$, and does not depend on the batch. The batches of diffusion models are often small and each image has a different noise level, so mixing them for statistics is meaningless (Section 11.1).
12. When the encoder and decoder are both linear layers and the loss is MSE, the subspace spanned by the optimal solution is the first $$k$$ principal components of PCA. It does not constrain the distribution of the latent, and decoding an arbitrary $$z$$ often does not give a plausible image (Section 12.1).

</details>

## 17. Key takeaways

- All the classic units in this post come with a NumPy implementation: linear layers, MLPs, activation functions, softmax / log-softmax, cross-entropy, BCE, hand-written backpropagation and the gradient check, a minimal autograd, gradient clipping, initialization, SGD / AdamW, learning-rate schedules, L2 regularization, dropout, convolution (loop and im2col), pooling, transposed convolution, Embedding, RNN and a complete training loop, and all of them have been checked against PyTorch.
- The weight shape of a PyTorch linear layer is `(d_out, d_in)`, and it computes $$xW^\top + b$$; this works for any number of leading dimensions.
- The cross-entropy function takes logits and does a numerically stable log-softmax internally; for BCE use the `with_logits` version.
- Gradients accumulate by default and must be zeroed at every step; `model.eval()` and `torch.no_grad()` are two different things.
- Regularization prevents overfitting and is a different thing from normalization; L2 regularization is equivalent to weight decay under SGD; dropout randomly zeroes values during training and scales by $$1/(1-p)$$, and does nothing at inference.
- Initialization should preserve the variance of the activations in every layer; when adding a new branch to an already trained network, initialize the last layer of the branch to 0.
- AdamW decouples weight decay from the gradient; warmup + cosine is the most common learning-rate schedule; diffusion models sample with EMA weights.
- A transposed convolution is the transpose of the convolution matrix and restores only the shape; when the kernel size is not divisible by the stride it produces checkerboards, which can be avoided with $$k = 4, s = 2$$ or "interpolation + convolution".
- A residual connection gives the gradient an identity path and normalization controls the numerical scale of every layer; only the two together can train very deep networks stably.
- BatchNorm depends on batch statistics; the U-Net of diffusion models uses GroupNorm and the Transformer uses LayerNorm or RMSNorm; conditional normalization (adaLN and so on) lets a condition control every layer through scale and shift.
- U-Net = encoder + decoder + skip concatenation at the same resolution, the classic backbone of diffusion models.
- Pitfalls: pass logits, not probabilities, to `F.cross_entropy`; if you forget `zero_grad()`, gradients accumulate across steps; if you forget `model.eval()` at inference, dropout still drops values randomly; PyTorch's SGD with momentum is a decayed accumulation, not a moving average.
