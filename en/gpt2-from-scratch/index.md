---
date: 2026-11-28 21:05:00 -0800
tags: [Transformer, GPT, LLM]
keywords: >-
  GPT-2, nanoGPT, build-nanogpt, llm.c, decoder-only Transformer, causal self-attention, scaled_dot_product_attention, multi-head attention, MLP, GELU tanh, pre-LN, LayerNorm, residual stream, weight tying, token embedding, position embedding, initialization, residual scaling, AdamW, weight decay groups, cosine learning rate, warmup, gradient clipping, dropout, Tiny Shakespeare, FineWeb-Edu, tiktoken, data loader, gradient accumulation, bf16, checkpoint, BPE, top-p, Hugging Face, Conv1D transpose, PyTorch, backpropagation, manual backward pass, LayerNorm backward, softmax Jacobian, vector-Jacobian product, gradient check, NumPy.
summary: >-
  Write GPT-2 from scratch so that it matches the official model exactly: causal self-attention, MLP, pre-LN blocks, and weight tying between the embedding and the output layer, with formulas, code and tensor shapes for every module, and a parameter count of exactly 124,439,808. Then the data pipeline, initialization, the training recipe with a complete training script, and generation and loading the official weights. A 2.9M-parameter GPT trained on Tiny Shakespeare on a CPU is compared directly with the n-gram model from the previous post, along with a counterexample without the causal mask. Hand-written backpropagation for every layer is a separate post.
layout: note
title: "GPT-2 from scratch: building and training the 124M model module by module"
lang: en
description: "GPT-2 from scratch in PyTorch: causal self-attention, MLP, pre-LN blocks, weight tying, exact 124M parameter count, the data pipeline, initialization, the training recipe and a complete training script, generation and loading the official weights, with a small GPT trained on Tiny Shakespeare on CPU."
---

<style>
.gpt-fig{margin:1.4em 0}
.gpt-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.gpt-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.gpt-fig svg .sm{font-size:11px;fill:#667085}
.gpt-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#475467}
.gpt-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# GPT-2 from scratch: building and training the 124M model module by module

[The LLM basics post](/deep-learning/en/llm-basics/) gave the overall picture of LLMs: next-token prediction, BPE tokenization, the decoder-only Transformer (see [the Transformer post, Section 3.1](/deep-learning/en/transformer-study/#31-the-transformer-flow-chart)), and decoding strategies. This post writes out the model in full. We use OpenAI's 2019 **GPT-2** [[1]](#ref-1), for three reasons:

1. **It is the skeleton of modern LLMs.** Llama, Qwen and similar models share its main structure and only replace a few components: the positional encoding (see [the Llama post, Section 5](/deep-learning/en/gpt2-to-llama/#sec-5)), the normalization, the activation function, and so on.
2. **The weights are public.** Our own implementation can load the official weights, so we can check it number by number.
3. **There are excellent reproductions.** Andrej Karpathy's nanoGPT [[3]](#ref-3), build-nanogpt [[4]](#ref-4) and llm.c [[5]](#ref-5) reproduce GPT-2 from scratch, and the code structure and training recipe in this post mostly follow them.

The code here uses the same module names as the official checkpoint, and the parameter count is exactly 124,439,808. Besides the model, we start from raw text and cover how to prepare the data and which parts a complete training script that can run for days needs. All the code is in the repository under [`code/llm/`](https://github.com/chaowang15/deep-learning/tree/main/code/llm). At the end we train a small 2.9M-parameter configuration on Tiny Shakespeare on a CPU and compare it directly with the n-gram language model from the previous post. The derivation and pure NumPy implementation of the backward pass of every layer, written by hand as in llm.c without autograd, is a separate post: [GPT-2 backprop by hand](/deep-learning/en/gpt2-backprop/).

## References

This post mainly follows the GPT-2 paper [[1]](#ref-1) and Karpathy's reproduction code [[3]](#ref-3)[[4]](#ref-4). The training hyperparameters follow the GPT-3 paper [[2]](#ref-2), and the dataset used for the reproduction is described in [[7]](#ref-7). Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] Main paper (GPT-2)**: Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. *Language Models are Unsupervised Multitask Learners*. OpenAI, 2019. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), [official code](https://github.com/openai/gpt-2) (TensorFlow)
- <a id="ref-2"></a>**[2] Training hyperparameters (GPT-3)**: Tom B. Brown et al. *Language Models are Few-Shot Learners*. NeurIPS 2020. [arXiv:2005.14165](https://arxiv.org/abs/2005.14165). Appendix B gives the learning rate, batch size, warmup and weight decay of the 125M model.
- <a id="ref-3"></a>**[3] The most concise reproduction (nanoGPT)**: Andrej Karpathy. [nanoGPT](https://github.com/karpathy/nanoGPT). A model file of about 300 lines; the module names and `from_pretrained` in this post match it.
- <a id="ref-4"></a>**[4] A step-by-step course (build-nanogpt)**: Andrej Karpathy. [build-nanogpt](https://github.com/karpathy/build-nanogpt) and the accompanying video *Let's reproduce GPT-2 (124M)*. Starting from an empty file, it builds the model commit by commit, speeds up training, and reproduces the 124M model on FineWeb-Edu.
- <a id="ref-5"></a>**[5] A C / CUDA implementation (llm.c)**: Andrej Karpathy. [llm.c](https://github.com/karpathy/llm.c). It does not depend on PyTorch and writes the forward and backward passes by hand; it reproduces the 124M model in about 90 minutes on 8 A100s.
- <a id="ref-6"></a>**[6] Illustrated guide**: Jay Alammar. [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/). A very clear illustrated blog post.
- <a id="ref-7"></a>**[7] Training data (FineWeb-Edu)**: Guilherme Penedo et al. *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale*. NeurIPS 2024 Datasets and Benchmarks. [arXiv:2406.17557](https://arxiv.org/abs/2406.17557), [dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background | Why write GPT-2 from scratch; what GPT-2 is; the overall pipeline; what you should know after reading |
| 2 | Notation | Formula symbols, code variables, shapes |
| 3 | Overall structure | Module names match the official checkpoint |
| 4 | Causal self-attention | One linear layer computes Q, K and V; splitting into heads; `is_causal=True` |
| 5 | MLP and Block | GELU (tanh approximation); pre-LN; the residual stream |
| 6 | The GPT model | Embeddings, weight tying, forward pass and loss; 124,439,808 parameters |
| 7 | Initialization | std 0.02; residual output layers scaled by another $$1/\sqrt{2L}$$; initial loss about $$\ln V$$ |
| 8 | Data | Tokenization, all documents concatenated into one token stream, uint16 shards, a DataLoader that takes x and y offset by one |
| 9 | Training | AdamW with grouped weight decay, warmup plus cosine, gradient clipping; the full training loop (gradient accumulation, bf16, evaluation, checkpoints); GPU speedups |
| 10 | Generation | Truncating the context, temperature, top-k, top-p |
| 11 | Loading the official weights | Conv1D weights must be transposed |
| 12 | Experiments | Training a small GPT on Tiny Shakespeare; a counterexample without the causal mask |
| 13 | Reproducing the full 124M | Commands, GPU memory, disk and time |
| 14–16 | Summary, self-check, key takeaways | |

### Prerequisites

- **Basic LLM concepts**: next-token prediction, inputs and targets offset by one, BPE, the causal mask, pre-LN, weight tying, estimating the parameter count, decoding strategies. See [the LLM basics post](/deep-learning/en/llm-basics/), especially [Section 3](/deep-learning/en/llm-basics/#3-language-modeling-predicting-the-next-token) and [Section 5](/deep-learning/en/llm-basics/#5-decoder-only-transformer).
- **The details of multi-head attention**: the Q, K and V projections, splitting into heads, scaled dot-product, concatenation. See [the Transformer post, Section 3.4](/deep-learning/en/transformer-study/#34-scaled-dot-product-attention-single-head) and [Section 3.5](/deep-learning/en/transformer-study/#35-multi-head-attention).
- **LayerNorm, residual connections, initialization, AdamW and learning rate schedules**: see [the neural network basics post](/deep-learning/en/nn-basics/), Sections [6](/deep-learning/en/nn-basics/#6-parameter-initialization), [7](/deep-learning/en/nn-basics/#7-optimizers-and-learning-rates), [10](/deep-learning/en/nn-basics/#10-residual-connections) and [11](/deep-learning/en/nn-basics/#11-normalization).

## 1. Background

### 1.1 Why write GPT-2 from scratch

There is still a distance between "knowing the concepts" and "being able to write it". Next-token prediction, the causal mask, pre-LN and weight tying are each easy on their own. But to write a program that really trains and whose results match the official model, we have to answer a long list of concrete questions: what shape the tensors have at each step, how one linear layer computes Q, K and V at the same time, what standard deviation to use for initialization, how raw text becomes batches, and how the official weight file fits into our own modules. These questions have no answers at the conceptual level. You only meet them when you write the code.

So the goal here is to turn the concepts from the LLM basics post into code that **runs and can load the official weights**. There is a hard criterion for "written correctly": the parameter count is exactly 124,439,808, and after loading the official checkpoint the outputs match number by number.

### 1.2 What GPT-2 is

GPT-2 is a family of decoder-only language models released by OpenAI in 2019, trained on WebText (about 8 million web pages, 40 GB of text). The title of the paper, *Language Models are Unsupervised Multitask Learners*, sums up its main finding: a model trained only to "predict the next token" can, once it is large enough, do reading comprehension, translation, summarization and other tasks without any task-specific training.

| Size | Parameters | Layers $$L$$ | Width $$d$$ | Heads $$h$$ |
|---|---|---|---|---|
| small | 124M | 12 | 768 | 12 |
| medium | 355M | 24 | 1024 | 16 |
| large | 774M | 36 | 1280 | 20 |
| XL | 1.56B | 48 | 1600 | 25 |

The four sizes have exactly the same structure, with a vocabulary of 50257 and a context length of 1024. The code in this post works for all four sizes; only these three numbers change.

### 1.3 The overall pipeline

From a piece of raw text to a model that continues text, there are roughly these steps:

1. **Data ([Section 8](#8-data-from-raw-text-to-training-batches)).** Use GPT-2's own BPE tokenizer to split the text into tokens, and concatenate all documents into one long token stream. Each time we take a segment, with the input $$x$$ and the target $$y$$ offset by one position, so the target is "the next token".
2. **Model ([Section 3](#3-overall-structure) to [Section 6](#6-the-gpt-model)).** Each token looks up its embedding, gets position information added, and enters a residual stream of fixed width. It passes through a stack of identical blocks (causal self-attention plus an MLP), and finally a LayerNorm and the output layer turn each position into a score over the whole vocabulary (logits).
3. **Training ([Section 7](#7-initialization), [Section 9](#9-training)).** Cross-entropy (see [the neural network basics post, Section 4.2](/deep-learning/en/nn-basics/#42-cross-entropy-and-one-hot)) measures the gap between prediction and target, backpropagation gives the gradients, and AdamW updates the parameters. Good initialization and a good learning rate schedule decide whether training is stable.
4. **Use ([Section 10](#10-generation), [Section 11](#11-loading-the-official-weights)).** The trained model samples one token at a time and appends it to the context to predict the next one. Or we can skip training and load the official weights directly.

Finally, [Section 12](#12-experiments-training-a-small-gpt-on-tiny-shakespeare) runs one complete training on a small dataset, and [Section 13](#13-reproducing-the-full-gpt-2-124m) works out the resources needed to reproduce the full 124M model. To derive and write the backward pass of every layer by hand without autograd, continue with the next post, [GPT-2 backprop by hand](/deep-learning/en/gpt2-backprop/).

### 1.4 What you should know after reading

After reading this post, you should be able to:

- draw the module structure of GPT-2, state the name and shape of every parameter and where it sits in the forward pass, and compute the parameter count;
- explain why the causal mask lets one forward pass train all positions at once, and what problem each of pre-LN, residual-scaled initialization and weight tying solves;
- describe the data pipeline from raw text to training batches, and the parts a complete training script consists of;
- load the official weights into your own implementation and know which matrices need to be transposed;
- write the backward pass of every layer by hand and check it against autograd.

## 2. Notation

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$B$$, $$T$$ | Batch size, sequence length | `B`, `T` | |
| $$T_{\max}$$ | Context length (1024 for GPT-2) | `block_size` | |
| $$V$$ | Vocabulary size (50257) | `vocab_size` | |
| $$L$$, $$h$$, $$d$$ | Number of layers, number of heads, hidden width ($$d$$ is $$d_{model}$$ in the original paper) | `n_layer`, `n_head`, `n_embd` | |
| $$d_h = d/h$$ | Width of each head (the same as $$d_k$$ in the Transformer post; 64 for GPT-2 small) | `C // n_head`, `hd` | |
| $$x_1, \dots, x_T$$ | Input tokens | `idx` | `[B, T]` |
| $$W_E$$ | Token embedding (shared with the output layer) | `wte.weight`, `lm_head.weight` | `[V, d]` |
| $$W_P$$ | Position embedding | `wpe.weight` | `[T_max, d]` |
| $$x^{(l)}$$ | Residual stream after layer $$l$$ (with a superscript; $$x_t$$ with a subscript is a token) | `x` | `[B, T, d]` |
| $$\tilde x$$ | Output of the final LayerNorm | `xf` | `[B, T, d]` |
| $$Q, K, V$$ | Query, key, value (split by head) | `q`, `k`, `v` | `[B, h, T, d_h]` |
| $$z$$ | Logits | `logits` | `[B, T, V]` |
| $$\mathcal{L}$$ | Cross-entropy loss | `loss` | Scalar |

## 3. Overall structure

The forward pass of GPT-2 has only four steps: look up the embeddings, pass through $$L$$ blocks, apply a final LayerNorm, and multiply by the transpose of the embedding matrix to get the logits (see [the neural network basics post, Section 4.1](/deep-learning/en/nn-basics/#41-logits-and-softmax)).

<span id="eq-1"></span>

$$
x^{(0)} = W_E[x_{1:T}] + W_P[1{:}T],\qquad
x^{(l)} = \mathrm{Block}_l\big(x^{(l-1)}\big),\qquad
z = \mathrm{LN}_f\big(x^{(L)}\big)\,W_E^\top
\tag{1}
$$

<figure class="gpt-fig">
<svg viewBox="0 0 780 400" role="img" aria-label="Module structure and parameter names of GPT-2">
  <rect x="250" y="355" width="280" height="32" rx="6" fill="#f3f5f7" stroke="#667085"/>
  <text x="390" y="376" text-anchor="middle">wte(idx) + wpe(pos) → [B, T, d]</text>
  <rect x="150" y="105" width="480" height="232" rx="10" fill="none" stroke="#98a2b3" stroke-dasharray="5 4"/>
  <text x="620" y="124" text-anchor="end" class="sm">transformer.h[0 … L−1], L Blocks in total</text>
  <rect x="250" y="285" width="280" height="30" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="390" y="305" text-anchor="middle">ln_1</text>
  <rect x="250" y="240" width="280" height="34" rx="6" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="390" y="255" text-anchor="middle">attn: c_attn (d → 3d) → causal attention</text><text x="390" y="269" text-anchor="middle" class="sm">→ c_proj (d → d)</text>
  <circle cx="390" cy="225" r="9" fill="#fff" stroke="#202124"/><text x="390" y="230" text-anchor="middle">+</text>
  <rect x="250" y="180" width="280" height="30" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="390" y="200" text-anchor="middle">ln_2</text>
  <rect x="250" y="135" width="280" height="34" rx="6" fill="#f8ece0" stroke="#b5651d"/>
  <text x="390" y="150" text-anchor="middle">mlp: c_fc (d → 4d) → GELU</text><text x="390" y="164" text-anchor="middle" class="sm">→ c_proj (4d → d)</text>
  <circle cx="390" cy="120" r="9" fill="#fff" stroke="#202124"/><text x="390" y="125" text-anchor="middle">+</text>
  <path d="M390 355 V317 M390 285 V276 M390 240 V234 M390 216 V212 M390 180 V171 M390 135 V129" stroke="#202124" fill="none"/>
  <path d="M390 330 H200 V225 H381" stroke="#3f7a4f" fill="none" stroke-width="1.6"/>
  <path d="M390 216 H215 V120 H381" stroke="#3f7a4f" fill="none" stroke-width="1.6"/>
  <text x="185" y="285" class="sm" text-anchor="end">residual</text><text x="200" y="170" class="sm" text-anchor="end">residual</text>
  <rect x="250" y="62" width="280" height="30" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="390" y="82" text-anchor="middle">transformer.ln_f</text>
  <rect x="250" y="15" width="280" height="32" rx="6" fill="#e5f1e7" stroke="#3f7a4f"/><text x="390" y="36" text-anchor="middle">lm_head (d → V, no bias) → [B, T, V]</text>
  <path d="M390 111 V94 M390 62 V49" stroke="#202124" fill="none"/>
  <path d="M530 31 H690 V371 H532" stroke="#b5651d" fill="none" stroke-dasharray="4 3"/>
  <text x="700" y="195" class="sm">the same</text><text x="700" y="211" class="sm">[V, d] matrix</text><text x="700" y="227" class="sm">(tied)</text>
</svg>
<figcaption>The structure and parameter names of GPT-2 (matching the official checkpoint). Each block has two residual connections: the outputs of attention and the MLP are both added back to the residual stream of width d; LayerNorm only acts on the input of each sublayer.</figcaption>
</figure>

#### Worked example: tensor shapes in one forward pass

Take GPT-2 small, batch size $$B = 2$$ and sequence length $$T = 8$$:

| Step | Tensor | Shape |
|---|---|---|
| Input tokens | `idx` | `[2, 8]` (integers) |
| Token embedding + position embedding | `x` | `[2, 8, 768]` |
| Q, K, V in attention, split into 12 heads | `q`, `k`, `v` | `[2, 12, 8, 64]` |
| Attention scores $$QK^\top/\sqrt{64}$$ | `att` | `[2, 12, 8, 8]` (upper triangle masked out) |
| Attention output, 12 heads concatenated back | `y` | `[2, 8, 768]` |
| MLP hidden layer | output of `c_fc` | `[2, 8, 3072]` |
| After 12 blocks | `x` | `[2, 8, 768]` (blocks do not change the shape) |
| Output logits | `logits` | `[2, 8, 50257]` |

The shape changes only inside attention, in the MLP hidden layer, and at the final logits (see [the neural network basics post, Section 4.1](/deep-learning/en/nn-basics/#41-logits-and-softmax)). Everywhere else we just add things on the **residual stream** of width 768.

## 4. Causal self-attention

#### A minimal example: causal attention

PyTorch's `F.scaled_dot_product_attention(..., is_causal=True)` is attention with a causal mask. Below we write it by hand, compare it with PyTorch, and verify that "changing future tokens does not affect past outputs":

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, h, T, dk = 2, 3, 5, 4
q, k, v = (torch.randn(B, h, T, dk) for _ in range(3))

def causal_attention(q, k, v):
    att = q @ k.transpose(-2, -1) / dk ** 0.5                   # [B, h, T, T]
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)    # True where j > i
    att = att.masked_fill(mask, float("-inf")).softmax(-1)      # future weights become 0
    return att @ v                                              # [B, h, T, dk]

y1 = causal_attention(q, k, v)
y2 = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print((y1 - y2).abs().max())                 # about 1e-7: the two are the same

k2, v2 = k.clone(), v.clone()
k2[:, :, -1] += 10; v2[:, :, -1] += 10       # change only the last position
y3 = causal_attention(q, k2, v2)
print((y3[:, :, :-1] - y1[:, :, :-1]).abs().max())   # 0: earlier outputs are unchanged
```

The second check is the reason a language model can train all positions in one forward pass: the output at position $$t$$ depends only on $$x_{\le t}$$, so using it to predict $$x_{t+1}$$ does not leak the answer.

**What attention does.** Attention is the only place in a block where different positions exchange information. Each position $$i$$ computes three things from its own vector: a query $$q_i$$ ("what information am I looking for"), a key $$k_j$$ ("what information do I have here") and a value $$v_j$$ ("the content you take away if you pick me"). Position $$i$$ takes the inner product of $$q_i$$ with the key $$k_j$$ of every position to get a "relevance" score, turns the scores into weights that sum to 1 with a softmax (see [the neural network basics post, Section 4.1](/deep-learning/en/nn-basics/#41-logits-and-softmax)), and then takes the weighted average of the values $$v_j$$ with those weights as its output. For example, when reading the "it" in "The cat ... it", the model can learn to make the inner product between its query and the key of "cat" the largest, and so move the information of "cat" over.

**The causal mask $$M$$.** When a language model predicts $$x_{t+1}$$, it must not peek at later tokens, so position $$i$$ can only attend to positions $$j \le i$$. We do this by adding $$-\infty$$ to the "future" scores before the softmax: $$M_{ij} = 0$$ ($$j \le i$$) and $$M_{ij} = -\infty$$ ($$j > i$$). Since $$e^{-\infty} = 0$$, the weights at those positions are exactly 0. For $$T = 3$$, row 1 sees only position 1, row 2 sees 1 and 2, row 3 sees 1, 2 and 3, and the whole upper triangle of the score matrix is masked out.

**Why multiple heads.** One head computes only one set of weights, so it can express only one pattern of "whom to attend to". Splitting the width $$d$$ into $$h$$ heads of width $$d_h = d/h$$, each with its own Q, K and V, lets the heads attend to different things at the same time: some look at the previous token, some look for the subject of the sentence, some match brackets. After the split, the total computation is the same as one head of width $$d$$.

**Why divide by $$\sqrt{d_h}$$.** The variance of the inner product of two random $$d_h$$-dimensional vectors grows linearly with $$d_h$$. If the scores are too large, the softmax gets close to one-hot and the gradient is almost zero. Dividing by $$\sqrt{d_h}$$ brings the variance of the scores back to about 1 (for the derivation see [the Transformer post, Section 3.4](/deep-learning/en/transformer-study/#34-scaled-dot-product-attention-single-head)).

**Implementation.** The attention layer first uses **one** linear layer `c_attn` to compute Q, K and V together ($$d \to 3d$$), then splits them into $$h$$ heads. Each head independently runs scaled dot-product attention with a causal mask in dimension $$d_h$$. Finally the heads are concatenated and projected back to $$d$$ with `c_proj`:

<span id="eq-2"></span>

$$
\mathrm{head}_i = \mathrm{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_h}} + M\right)V_i,\qquad
\mathrm{Attn}(x) = \big[\mathrm{head}_1; \dots; \mathrm{head}_h\big]\,W_O
\tag{2}
$$

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # W_Q, W_K, W_V in one matrix
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)       # W_O
        self.c_proj.RESIDUAL_SCALE = True  # scaled down at init, see Section 7
        self.n_head, self.n_embd = cfg.n_head, cfg.n_embd
        self.dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)    # each [B, T, C]
        # [B, T, C] -> [B, T, h, C/h] -> [B, h, T, C/h]: each head computes independently
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # Eq. (2): softmax(q k^T / sqrt(d_h) + M) v; uses FlashAttention automatically on GPU
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)      # concatenate the heads
        return self.resid_drop(self.c_proj(y))
```

> **Pitfalls**
>
> 1. **Splitting into heads is `view` and then `transpose`, and the order cannot be reversed.** In the output of `c_attn`, the 64 dimensions of one head are contiguous, so we first `view(B, T, h, C/h)` to cut out the heads and then move the head dimension to the front. Calling `view(B, h, T, C/h)` directly gives the right shape, but each "head" gets scrambled data.
> 2. **Call `contiguous()` before concatenating.** After `transpose` the memory is not contiguous, and `view` raises an error; `reshape` also works.
> 3. **The scaling factor uses the width of each head**, $$\sqrt{d_h} = 8$$, not $$\sqrt{d}$$.
> 4. **Dropout** (see [the neural network basics post, Section 8](/deep-learning/en/nn-basics/#8-regularization-and-train--eval-modes)) **is active only during training.** `F.scaled_dot_product_attention` does not know whether the model is in training or evaluation mode, so you must set `dropout_p` yourself based on `self.training`.

## 5. MLP and Block

### 5.1 MLP

**What the MLP does.** Attention moves information between positions, but it is essentially a weighted average of the values $$v_j$$ of all positions, and applies only a linear transformation to the vector at each position. The MLP applies a nonlinear transformation to each position **independently** (the same parameters are used at all positions), which gives the model the ability to "process" information. The large amount of factual knowledge a model memorizes is generally believed to be stored mainly in the MLP parameters: in each block of GPT-2 small, the MLP accounts for two thirds of the parameters ($$8d^2$$ against $$4d^2$$ for attention). The hidden width $$4d$$ is a rule of thumb inherited from the original Transformer: expand first, then project back, so that the nonlinearity works in a wider space.

**Structure.** Two fully connected layers with hidden width $$4d$$ and the GELU activation (see [the neural network basics post, Section 3.3](/deep-learning/en/nn-basics/#33-common-activation-functions)). GPT-2 used the tanh approximation of GELU, and to load the official weights we must use the same one:

$$
\mathrm{MLP}(x) = \mathrm{GELU}(x W_1 + b_1)\,W_2 + b_2,\qquad
\mathrm{GELU}(u) \approx \tfrac{1}{2}u\Big(1 + \tanh\!\big(\sqrt{2/\pi}\,(u + 0.044715\,u^3)\big)\Big)
$$

```python
class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.gelu = nn.GELU(approximate="tanh")      # the approximation GPT-2 uses
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.c_proj.RESIDUAL_SCALE = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.c_proj(self.gelu(self.c_fc(x))))
```

### 5.2 Block: pre-LN and the residual stream

<span id="eq-3"></span>

$$
x \leftarrow x + \mathrm{Attn}\big(\mathrm{LN}_1(x)\big),\qquad
x \leftarrow x + \mathrm{MLP}\big(\mathrm{LN}_2(x)\big)
\tag{3}
$$

```python
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))    # normalize only the input of the sublayer
        x = x + self.mlp(self.ln_2(x))     # the residual stream itself is never normalized
        return x
```

**The residual stream view.** We can think of the residual stream $$x$$ as a "bus" running from the input to the output: each attention layer and MLP layer reads from the bus (through a LayerNorm), computes an increment, and adds it back. Attention moves information **between positions** (it is the only place where different tokens communicate), and the MLP transforms **within each position**. Gradients flow straight back to the first layer along the additions on the bus, which is why deep pre-LN Transformers are easy to train.

## 6. The GPT model

### 6.1 Embeddings, weight tying and the forward pass

**An embedding is a table lookup.** `nn.Embedding(V, d)` is just a $$V \times d$$ matrix: given the token id $$j$$, the output is row $$j$$ (see [the neural network basics post, Section 13.1](/deep-learning/en/nn-basics/#131-embedding)). It is equivalent to "a one-hot vector times the matrix", but we never need to build the $$V$$-dimensional one-hot vector. This matrix is a trainable parameter: after training, tokens that are used in similar ways get similar row vectors.

**Position embedding.** Attention is insensitive to the order of its input: if we shuffle the sequence, the weighted average at each position stays the same (it just moves with the position). So the information of "which position" must be added. The original Transformer used fixed sine and cosine functions; GPT-2 is simpler and learns one vector `wpe` for each of the 1024 positions, added to the token embedding. The price is that the length cannot exceed 1024 and the model cannot extrapolate to longer sequences; Llama later switched to RoPE to solve this ([From GPT-2 to Llama, Section 5](/deep-learning/en/gpt2-to-llama/#sec-5)).

**Why the input and output can share one matrix.** On the input side, the embedding maps a token to a vector; on the output side, the LM head scores every token, and the score is the inner product of the hidden vector with the row of that token. Both need the same thing, a "semantic vector of the token": tokens with similar meanings should get similar vectors on input, and should also get similar scores in similar contexts on output. Sharing saves 38.6M parameters, and the input vectors of low-frequency tokens also receive gradients from the output side.

```python
@dataclass
class GPTConfig:
    block_size: int = 1024    # T_max
    vocab_size: int = 50257   # 256 bytes + 50000 merges + <|endoftext|>
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),    # W_E
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),    # W_P: learned position embedding
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            ln_f=nn.LayerNorm(cfg.n_embd),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying: same [V, d] tensor
        self.apply(self._init_weights)                       # Section 7

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size
        pos = torch.arange(T, device=idx.device)
        # Eq. (1)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))      # [B, T, V]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
```

### 6.2 Parameter count

Instantiate `GPT(GPTConfig())` and count the parameters:

```python
n = sum(p.numel() for p in model.parameters())   # a shared tensor is counted once
print(f"{n:,}")                                   # 124,439,808
```

This matches the hand calculation in [the LLM basics post, Section 5.4](/deep-learning/en/llm-basics/#54-parameter-count-and-compute) exactly. The token embedding accounts for 38.6M (31%), and the 12 blocks account for 85.05M. `model.parameters()` returns a shared tensor only once; if we add up `wte.weight` and `lm_head.weight` separately by hand, we count 38.6M too many and get 163M.

> **Pitfalls**
>
> 1. **Weight tying must share the same `Parameter`, not copy the values.** `wte.weight = lm_head.weight` makes the two point to the same tensor, and gradients from both the input and output paths accumulate on it. If you copy the values with `copy_`, the two drift apart once training starts.
> 2. **Use `reshape` rather than `view` in the loss.** The targets are often a slice such as `idx[:, 1:]`, which is not contiguous in memory, and `view` raises an error.
> 3. **The position embedding is learned, and there are only $$T_{\max}$$ of them.** An input longer than 1024 goes out of range, so generation must truncate the context ([Section 10](#10-generation)).

## 7. Initialization

### 7.1 std 0.02 and residual scaling

The initialization rule of GPT-2: the weights of all linear layers and embeddings use $$\mathcal{N}(0, 0.02^2)$$ and the biases are 0; for the **two projection layers that write back into the residual stream** (the `c_proj` in attention and in the MLP), the standard deviation is further multiplied by $$1/\sqrt{2L}$$.

**Why scale.** The residual stream accumulates layer by layer: $$x^{(L)} = x^{(0)} + \sum_{k=1}^{2L} f_k$$, and each block contributes two terms. If the terms are independent and each has variance $$\sigma^2$$, the variance after summing is $$2L\sigma^2$$, which grows linearly with the number of layers. Shrinking the standard deviation of each term by a factor of $$\sqrt{2L}$$ keeps the total variance on the order of $$\sigma^2$$, independent of the number of layers.

```python
def _init_weights(self, m):
    if isinstance(m, nn.Linear):
        std = 0.02
        if hasattr(m, "RESIDUAL_SCALE"):
            std *= (2 * self.cfg.n_layer) ** -0.5     # each block writes to the stream twice
        nn.init.normal_(m.weight, mean=0.0, std=std)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
```

0.02 is roughly on the order of $$1/\sqrt{d}$$ ($$1/\sqrt{768} = 0.036$$). This follows the idea of Xavier initialization: keep the variance of each layer's output from changing with the width ([the neural network basics post, Section 6](/deep-learning/en/nn-basics/#6-parameter-initialization)).

### 7.2 Checking the initial loss

Right after initialization, the model's prediction for the next token should be close to uniform, and the loss close to $$\ln V$$:

```python
idx = torch.randint(0, 50257, (4, 65))
_, loss = model(idx[:, :-1], idx[:, 1:])     # inputs and targets offset by one
print(loss)                                   # about 10.99, ln(50257) = 10.825
_, wrong = model(idx[:, :-1], idx[:, :-1])  # forgot the offset: the target is the input itself
print(wrong)                                  # about 9.95, clearly below 10.8
```

The second line shows something interesting: **when we forget the offset, the untrained model's loss is already lower.** Because of weight tying, the output layer's score for token $$j$$ is $$\mathrm{LN}_f(x^{(L)})\cdot W_E[j]$$, and the residual stream already contains the embedding $$W_E[x_t]$$ of the input token, so "output equals input" naturally scores higher. During training this loophole is exploited quickly and the loss drops fast, but the model learns nothing.

## 8. Data: from raw text to training batches

The previous sections wrote the model, whose input is an integer tensor of shape `[B, T]`. This section explains where that tensor comes from: download the raw text, tokenize it, save it as token files, split it into training and validation sets, and take one batch at each training step. The code is in [`prepare_data.py`](https://github.com/chaowang15/deep-learning/blob/main/code/llm/prepare_data.py) and the `DataLoaderLite` in [`train_gpt2.py`](https://github.com/chaowang15/deep-learning/blob/main/code/llm/train_gpt2.py), and the overall approach is the same as build-nanogpt [[4]](#ref-4).

<figure class="gpt-fig">
<svg viewBox="0 0 780 250" role="img" aria-label="Data pipeline: raw text, tokenization, concatenation, saving to disk, taking batches">
  <defs><marker id="dar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#475467"/></marker></defs>
  <rect x="10" y="12" width="132" height="54" rx="6" fill="#f3f5f7" stroke="#667085"/>
  <text x="76" y="35" text-anchor="middle">Raw text</text><text x="76" y="53" text-anchor="middle" class="sm">document by document</text>
  <rect x="168" y="12" width="132" height="54" rx="6" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="234" y="35" text-anchor="middle">Tokenize</text><text x="234" y="53" text-anchor="middle" class="sm">text → integer ids</text>
  <rect x="326" y="12" width="132" height="54" rx="6" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="392" y="35" text-anchor="middle">Concatenate</text><text x="392" y="53" text-anchor="middle" class="sm">EOT before each doc</text>
  <rect x="484" y="12" width="132" height="54" rx="6" fill="#f8ece0" stroke="#b5651d"/>
  <text x="550" y="35" text-anchor="middle">Save as shards</text><text x="550" y="53" text-anchor="middle" class="sm">uint16, shard 0 = val</text>
  <rect x="642" y="12" width="128" height="54" rx="6" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="706" y="35" text-anchor="middle">DataLoader</text><text x="706" y="53" text-anchor="middle" class="sm">cut out x and y</text>
  <path d="M142 39 H164" stroke="#475467" marker-end="url(#dar)"/><path d="M300 39 H322" stroke="#475467" marker-end="url(#dar)"/><path d="M458 39 H480" stroke="#475467" marker-end="url(#dar)"/><path d="M616 39 H638" stroke="#475467" marker-end="url(#dar)"/>
  <text x="390" y="98" text-anchor="middle" class="sm">token stream (E is &lt;|endoftext|&gt;; a, b, c are the tokens of three documents)</text>
  <g font-family="SF Mono,Menlo,Consolas,monospace">
    <rect x="110" y="110" width="40" height="30" fill="#fde7e7" stroke="#98a2b3"/><text x="130" y="130" text-anchor="middle" class="mono">E</text>
    <rect x="150" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="170" y="130" text-anchor="middle" class="mono">a1</text>
    <rect x="190" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="210" y="130" text-anchor="middle" class="mono">a2</text>
    <rect x="230" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="250" y="130" text-anchor="middle" class="mono">a3</text>
    <rect x="270" y="110" width="40" height="30" fill="#fde7e7" stroke="#98a2b3"/><text x="290" y="130" text-anchor="middle" class="mono">E</text>
    <rect x="310" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="330" y="130" text-anchor="middle" class="mono">b1</text>
    <rect x="350" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="370" y="130" text-anchor="middle" class="mono">b2</text>
    <rect x="390" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="410" y="130" text-anchor="middle" class="mono">b3</text>
    <rect x="430" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="450" y="130" text-anchor="middle" class="mono">b4</text>
    <rect x="470" y="110" width="40" height="30" fill="#fde7e7" stroke="#98a2b3"/><text x="490" y="130" text-anchor="middle" class="mono">E</text>
    <rect x="510" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="530" y="130" text-anchor="middle" class="mono">c1</text>
    <rect x="550" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="570" y="130" text-anchor="middle" class="mono">c2</text>
    <rect x="590" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="610" y="130" text-anchor="middle" class="mono">c3</text>
    <rect x="630" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="650" y="130" text-anchor="middle" class="mono">…</text>
  </g>
  <path d="M112 152 V160 H428 V152" stroke="#2f5d8a" fill="none" stroke-width="1.6"/>
  <text x="270" y="176" text-anchor="middle">x: one row of T = 8 tokens</text>
  <path d="M152 190 V198 H468 V190" stroke="#b5651d" fill="none" stroke-width="1.6"/>
  <text x="310" y="214" text-anchor="middle">y: the same window shifted by one; the target at position t is token t+1</text>
  <text x="560" y="176" class="sm">the next row continues from b4</text>
  <text x="390" y="240" text-anchor="middle" class="sm">A window may cross a document boundary; on seeing E, the model knows what came before is unrelated</text>
</svg>
<figcaption>The data pipeline. All documents are concatenated into one token stream and cut into fixed-length windows during training, with no padding, so every position predicts a real next token.</figcaption>
</figure>

### 8.1 Datasets

| | Tiny Shakespeare | WebText (used to train the original GPT-2) | FineWeb-Edu sample-10BT (to reproduce 124M) |
|---|---|---|---|
| Content | Excerpts of Shakespeare's plays, a single text file | Web pages linked from Reddit posts with at least 3 upvotes, deduplicated, Wikipedia removed | "Educational" English web pages filtered from Common Crawl |
| Size | 1,115,394 characters (1.1 MB) | About 8 million documents, 40 GB | About 10 billion GPT-2 tokens |
| Availability | Public, one link | Not released | Public, a dataset on Hugging Face |
| Use in this post | The CPU experiment in [Section 12](#12-experiments-training-a-small-gpt-on-tiny-shakespeare) | None | The full reproduction in [Section 13](#13-reproducing-the-full-gpt-2-124m) |

The beginning of Tiny Shakespeare looks like this:

```
First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.
```

FineWeb-Edu [[7]](#ref-7) was built as follows: first use Llama-3-70B to rate the "educational value" of about 450,000 web pages from 0 to 5, train a small classifier on these annotations, then use the classifier to score all FineWeb pages and keep those with a score of 3 or higher. sample-10BT is a random sample of about 10 billion tokens from it. Each record in the dataset has fields such as `text`, `url` and `score`, and training uses only `text`. build-nanogpt chose it for its quality: a 124M model trained on 10 billion tokens of it already beats the original GPT-2 trained on WebText on HellaSwag.

### 8.2 Tokenization: GPT-2's own tokenizer

GPT-2's tokenizer is byte-level BPE (for the principle and code see [the LLM basics post, Section 4](/deep-learning/en/llm-basics/#4-tokenization-turning-text-into-tokens)), and its vocabulary 50257 = 256 bytes + 50000 merges + 1 special token `<|endoftext|>` (id 50256). To load the official weights or compare with the official model, we must use the same tokenizer. OpenAI's `tiktoken` library provides it:

```python
import tiktoken
enc = tiktoken.get_encoding("gpt2")
enc.n_vocab                       # 50257
enc.eot_token                     # 50256, i.e. <|endoftext|>
enc.encode_ordinary("Hello world")         # [15496, 995]: 'Hello', ' world'
enc.encode_ordinary(" Hello world")        # [18435, 995]: ' Hello', ' world'
enc.encode_ordinary("ROMEO:\nBut, soft!")  # [33676, 4720, 25, 198, 1537, 11, 2705, 0]
                                           # 'ROM' 'EO' ':' '\n' 'But' ',' ' soft' '!'
```

Two things are worth noticing. The space belongs to the word after it (`' world'` is one token), so "Hello" with and without a leading space are two different tokens. And ROMEO, an uppercase word that is rare on the web, is split into two pieces. With GPT-2's tokenizer, the Tiny Shakespeare training part has 301,967 tokens and the validation part has 36,060 (each including one `<|endoftext|>` at the beginning), about 3.3 characters per token on average. In a 1-million-token shard of FineWeb-Edu there are 881 `<|endoftext|>`, so each document has about 1100 tokens on average.

The small experiment in [Section 12](#12-experiments-training-a-small-gpt-on-tiny-shakespeare) does not use GPT-2's tokenizer but a BPE with a vocabulary of 1024 that we train ourselves. The reason is the size of the embedding: with a vocabulary of 50257 and a width of 192, the `wte` matrix alone has 9.65M parameters, more than three times the rest of the model (about 2.7M); and Tiny Shakespeare has only about 340,000 tokens after GPT-2 tokenization, so most vocabulary entries never appear. `prepare_data.py` supports both:

```bash
python prepare_data.py shakespeare                      # GPT-2 tokenizer (tiktoken)
python prepare_data.py shakespeare --tokenizer bpe1024  # own BPE, trained on train set only
python prepare_data.py fineweb                          # FineWeb-Edu, 100 shards
```

### 8.3 Saving token files

We tokenize only once and save the result on disk, so training reads integers directly. The core of how `prepare_data.py` processes FineWeb-Edu:

```python
def tokenize_doc(doc):
    ids = [eot] + enc.encode_ordinary(doc["text"])     # put <|endoftext|> before each document
    return np.array(ids, dtype=np.uint16)              # all GPT-2 ids are below 65536

buf = np.empty(shard_size, dtype=np.uint16)            # one shard has 100M tokens
fill, shard = 0, 0
for toks in pool.imap(tokenize_doc, dataset):          # tokenize with multiple processes
    while len(toks):  # a document across shards is split in two
        k = min(shard_size - fill, len(toks))
        buf[fill:fill + k] = toks[:k]
        fill, toks = fill + k, toks[k:]
        if fill == shard_size:
            split = "val" if shard == 0 else "train"   # shard 0 is the validation set
            np.save(f"{out}/{split}_{shard:06d}.npy", buf)
            shard, fill = shard + 1, 0
```

These lines contain four design choices:

1. **All documents are concatenated into one long sequence, with no padding.** Documents have different lengths, and if each were padded to 1024 on its own, short documents would waste a lot of computation. After concatenation, every training window is filled with real tokens. A window may cross a document boundary, and the `<|endoftext|>` placed in front tells the model that "what came before is unrelated to what follows". The GPT-3 paper [[2]](#ref-2) explicitly describes this packing, and attention is not masked at document boundaries; the model learns by itself to ignore the earlier text after an `<|endoftext|>`. This is also why `<|endoftext|>` is used as the prompt for "start a new document from scratch" during generation.
2. **Store as uint16.** Each token takes 2 bytes, so 10 billion tokens are 20 GB; with int64 it would be 80 GB. A model with a vocabulary above 65536 (for example Llama 3 with a 128K vocabulary) needs uint32.
3. **Shards.** Each shard has 100M tokens (200 MB). During training only one shard is read into memory at a time, and the next one is read when we switch shards.
4. **The validation set does not overlap with the training set.** The documents of FineWeb-Edu are already shuffled, so using shard 0 as the validation set is enough. Tiny Shakespeare is one whole play script, so we split by position: the first 90% of the characters for training and the last 10% for validation. Our own BPE is also trained only on the training part, so the validation set is unseen text for the tokenizer as well.

Finally we write a `meta.json` that records the tokenizer, the vocabulary size, the id of `<|endoftext|>` and the number of tokens in each shard, and the training script reads it to set `vocab_size`. The result of tokenizing Tiny Shakespeare with BPE-1024: 411,158 tokens for training and 49,416 tokens for validation; it is the same tokenization as used in [the LLM basics post, Section 9](/deep-learning/en/llm-basics/#9-experiments-tokenization-and-n-gram-language-models-on-tiny-shakespeare).

### 8.4 DataLoader: taking one batch per step

During training, `DataLoaderLite` takes $$BT + 1$$ consecutive tokens from the token stream, arranges the first $$BT$$ into `x` and the last $$BT$$ into `y`, so `y` is exactly `x` shifted by one:

```python
class DataLoaderLite:
    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.pos : self.pos + B * T + 1]   # one extra token: last target
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.pos += B * T  # the next batch continues after this one
        if self.pos + B * T + 1 > len(self.tokens):  # shard used up, switch to the next
            self.reset((self.shard + 1) % len(self.shards))
        return x, y
```

Take $$B = 2$$ and $$T = 4$$: `buf` is 9 tokens $$t_0, \dots, t_8$$; the two rows of `x` are $$(t_0..t_3)$$ and $$(t_4..t_7)$$, and the two rows of `y` are $$(t_1..t_4)$$ and $$(t_5..t_8)$$. Reading sequentially guarantees that in one pass every token is trained on exactly once, which is one epoch.

**Sequential reading or random windows?** For FineWeb-Edu, sequential reading is fine: the documents are already shuffled, and one step of about 500,000 tokens covers several hundred different documents. Tiny Shakespeare is different: it is one whole play script in order, and a step of the small experiment has only $$32 \times 128 = 4096$$ tokens, so with sequential reading all 32 rows of a batch come from the same scene, and neighboring steps come from neighboring scenes, so the gradients are highly correlated. `DataLoaderLite` therefore also has a random mode (`--random_windows`), in which each row picks a random starting point in the current shard. Training the same model for 300 steps:

| How batches are taken | Step 100 | Step 200 | Step 300 |
|---|---|---|---|
| Sequential reading | 4.91 | 4.58 | 4.46 |
| Random windows | 4.74 | 4.32 | **4.21** |

The numbers are the loss (nats / token) on the whole validation set. The experiment in [Section 12](#12-experiments-training-a-small-gpt-on-tiny-shakespeare) uses random windows.

> **Pitfalls**
>
> 1. **Take $$BT + 1$$ tokens.** If you take only $$BT$$, the last position has no target, and the shapes do not match in `view` either.
> 2. **Convert uint16 to int64 after reading.** `nn.Embedding` and `F.cross_entropy` require long indices; doing arithmetic such as subtraction directly on uint16 can also overflow.
> 3. **The validation set must not overlap with the training set.** If you take random windows from the same text for both training and validation, the validation loss is too low because the content has been seen.
> 4. **Use `encode_ordinary` rather than `encode`.** The string `<|endoftext|>` may really appear in a web page; `encode_ordinary` tokenizes it as ordinary text and does not turn it into the special token.
> 5. **After padding the vocabulary to 50304 ([Section 9.3](#93-speedups-on-gpu)), the 47 extra ids never appear in the training data.** After training their probabilities are close to zero, but if one is sampled during generation, the tokenizer cannot find a corresponding byte, so they must be filtered out.

## 9. Training

### 9.1 The training recipe

The GPT-2 paper does not give the full training details. The commonly used recipe comes from the setting for the same size (125M) in the GPT-3 paper [[2]](#ref-2), and build-nanogpt [[4]](#ref-4) reproduces it the same way:

| Item | GPT-3 125M setting | This post's small experiment |
|---|---|---|
| Optimizer | AdamW, $$\beta = (0.9, 0.95)$$, $$\epsilon = 10^{-8}$$ | Same |
| Weight decay | 0.1, applied only to matrices (weights of linear layers and embeddings) | Same |
| Learning rate | Peak $$6\times10^{-4}$$, linear warmup then cosine decay to 10% of the peak | Peak $$10^{-3}$$, 100 warmup steps, cosine down to $$10^{-4}$$ |
| Batch size | About 500,000 tokens (for example $$512 \times 1024$$) | $$32 \times 128 = 4096$$ tokens |
| Gradient clipping | Global norm 1.0 | Same |
| Dropout | 0 (there is enough data) | 0.2 (the data is only 410,000 tokens) |

```python
def configure_optimizers(self, weight_decay, lr, betas=(0.9, 0.95)):
    params = [p for p in self.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]       # weight matrices and embeddings
    no_decay = [p for p in params if p.dim() < 2]     # biases and LayerNorm parameters
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-8)

def lr_at(step):                                      # warmup + cosine
    if step < WARMUP:
        return MAX_LR * (step + 1) / WARMUP
    r = (step - WARMUP) / (STEPS - WARMUP)
    return MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (1 + math.cos(math.pi * r))

for step in range(STEPS):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = train_loader.next_batch()                  # y is x shifted by one (Section 8.4)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
```

This is the smallest training loop, and [Section 9.2](#92-the-complete-training-loop) extends it into a complete training script.

**What each item in the recipe does.**

- **AdamW**: it keeps a moving average of the gradient (first moment) and a moving average of the squared gradient (second moment) for each parameter, and uses their ratio as the update direction, so the step size of each parameter adapts automatically to the size of its own gradients; weight decay and the gradient update are done separately. See [the neural network basics post, Section 7.1](/deep-learning/en/nn-basics/#71-from-sgd-to-adamw).
- **Weight decay**: each step pulls the weights a little toward 0 to keep individual weights from growing too large; it is a form of regularization.
- **Learning rate warmup**: at the start of training the parameters are random, the gradient directions are very unreliable, and AdamW's second-moment estimate is not accurate yet. A large learning rate then easily pushes the model into a very bad region in one step and makes the loss diverge. Warmup raises the learning rate linearly from near 0 to the peak.
- **Cosine decay**: late in training, the learning rate is gradually lowered so that the parameters settle in the valley of the loss instead of bouncing back and forth near the bottom. The curves of both are in [the neural network basics post, Section 7.2](/deep-learning/en/nn-basics/#72-learning-rate-schedules).
- **Gradient clipping**: compute the norm of the one big vector formed by concatenating the gradients of all parameters (the global norm), and if it exceeds 1.0, scale the whole gradient down proportionally to 1.0. When an unusual batch occasionally produces a suddenly huge gradient, clipping keeps this step from ruining the model; the direction is unchanged and only the step size is limited.
- **Batch size**: the number of tokens used at each step to estimate the gradient. The larger it is, the less noisy the gradient and the larger the learning rate we can use, but the more expensive each step.

**Why $$\beta_2 = 0.95$$.** The default 0.999 makes the second-moment estimate remember gradients from a long time ago, so after the occasional gradient spike in large-model training, the update size is off for a long time; 0.95 lets it adapt faster. **Why not decay biases and LayerNorm.** They are one-dimensional scales and shifts with very few parameters, and decaying them only weakens the expressiveness of the model without acting as regularization (see [the neural network basics post, Section 8.2](/deep-learning/en/nn-basics/#82-regularization-l2-and-l1)).

### 9.2 The complete training loop

The loop above is only enough to run for a few minutes on a CPU. Real training for several hours to several days also needs gradient accumulation, mixed precision (see [the large-scale training post, Section 3.2](/deep-learning/en/large-scale-training/#sec-3.2)), periodic evaluation and generation, logging, checkpoints and resuming. [`train_gpt2.py`](https://github.com/chaowang15/deep-learning/blob/main/code/llm/train_gpt2.py) puts all of these in one file, and the main loop looks like this:

```python
grad_accum = total_batch // (B * T)            # e.g. 2**19 // (16 * 1024) = 32
for step in range(start, max_steps + 1):
    if step % eval_every == 0:
        evaluate(model, val_loader)            # fixed val tokens, eval() + no_grad
    if step > start and step % ckpt_every == 0:
        save(step)                             # weights, optimizer, step, data pos, RNG
    if step % sample_every == 0:
        sample(step)                           # generate a short text
    if step == max_steps:
        break

    opt.zero_grad(set_to_none=True)
    for _ in range(grad_accum):                # one update = grad_accum small batches
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)  # forward in bf16, weights and gradients stay fp32
        (loss / grad_accum).backward()         # gradients accumulate in .grad
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    opt.step()
    log(step, loss, lr, norm, tokens_per_sec)
```

Item by item:

**Gradient accumulation.** The 124M recipe asks for about 500,000 tokens per step ($$2^{19} = 524{,}288$$), and one GPU cannot hold a batch of $$512 \times 1024$$ at once. The approach is to compute only $$B \times T$$ tokens at a time, do this `grad_accum` times in a row, let the gradients accumulate in `.grad`, and update once at the end. Since `F.cross_entropy` averages over the batch, each loss must first be divided by `grad_accum`, so that the accumulated result equals the average gradient of the large batch. [`train_checks.py`](https://github.com/chaowang15/deep-learning/blob/main/code/llm/train_checks.py) verifies this on a small GPT: the gradient computed on 8 sequences at once and the gradient from four small batches of 2 sequences, each divided by 4 and accumulated, differ by at most $$8 \times 10^{-9}$$ (floating-point error); if we forget to divide by 4, the norm of the gradient is exactly 4.000 times as large.

**Mixed precision.** `torch.autocast(dtype=torch.bfloat16)` makes matrix multiplications compute in bf16, while the parameters, gradients and optimizer state stay fp32. bf16 has as many exponent bits as fp32, so the same numeric range, and small gradients do not underflow to zero as in fp16, so we do not need the `GradScaler` used in fp16 training. It changes only the precision of the computation: on the same small GPT, the fp32 loss is 6.9517 and the bf16 autocast loss is 6.9516. All GPUs from the RTX 30 series on support bf16.

**Evaluation.** Every `eval_every` steps, we compute the average loss on a **fixed** batch of validation tokens (each time we `reset()` to the start of the validation set), so the validation losses at different steps can be compared directly. Before evaluation, `model.eval()` turns off dropout, and after evaluation `model.train()` turns it back on.

**Generation.** Every `sample_every` steps we generate a piece of text with a fixed prompt and random seed. Loss numbers are abstract, while samples show directly what stage the model has reached. For example, the sample at step 300 on Tiny Shakespeare already has the format of "character name, colon, newline", but most words are still misspelled.

**Checkpoints and resuming.** When training for several days, a power outage or preemption partway through is common. A checkpoint must store more than the weights:

| What to store | Why |
|---|---|
| Model weights | The result of training itself |
| Optimizer state | AdamW's first and second moments; losing them is like warming up again |
| Step | The learning rate schedule must continue from this step |
| The DataLoader position (which shard, which token) and its RNG state | Otherwise a resumed run repeats data it has already seen |
| Global RNG state | Random operations such as dropout can be reproduced |

A check on Tiny Shakespeare: train for 300 steps and save a checkpoint, exit, and restart with `--resume`; the validation loss at step 300 is exactly the same as before exiting (4.4499), and training continues from there.

**Logging.** Print one line every 10 steps and also write it to `log.txt`:

```
step    200 | loss 4.3487 | lr 9.94e-04 | norm 0.60 | 638 ms | 6,419 tok/s
```

During training these are the main numbers to watch:

| Number | What normal looks like | What to check first when abnormal |
|---|---|---|
| Loss at step 0 | About $$\ln V$$ ([Section 7.2](#72-checking-the-initial-loss)) | Initialization, the missing offset |
| Training loss | Decreases steadily, with occasional small spikes | The learning rate is too large; the data has lots of repetition or garbage |
| Gap between training and validation loss | Almost zero when there is plenty of data | A growing gap is overfitting; if the validation loss is far lower than the training loss, check for data leakage or the mask ([Section 12.3](#123-a-counterexample-removing-the-causal-mask)) |
| Gradient norm `norm` | Around 1 or below after warmup, changing slowly | Persistently large or jumping wildly means training is unstable |
| Tokens per second | Stable | A sudden slowdown is most likely slow data loading or shard switching |

The whole script supports CUDA, Apple's MPS and CPU, and automatically turns on TF32 and bf16 on a GPU. Usage:

```bash
cd code/llm
python prepare_data.py shakespeare --tokenizer bpe1024
python train_gpt2.py --data ../data/shakespeare_bpe1024 --preset tiny --random_windows
```

`--preset tiny` is the small configuration of [Section 12](#12-experiments-training-a-small-gpt-on-tiny-shakespeare), and `--preset gpt2-124m` is the full 124M recipe ([Section 13](#13-reproducing-the-full-gpt-2-124m)); any item can be overridden with command-line arguments.

### 9.3 Speedups on GPU

When training the real 124M model on a GPU, build-nanogpt adds the following measures one after another. None of them changes the math of the model; they only change how it is computed:

| Measure | How | Effect |
|---|---|---|
| TF32 / BF16 mixed precision | `torch.set_float32_matmul_precision("high")`, `torch.autocast(dtype=torch.bfloat16)` | Matrix multiplications use tensor cores, several times faster |
| `torch.compile` | Compile the whole model | Fuses elementwise operations and reduces GPU memory reads and writes |
| FlashAttention | Chosen automatically by `F.scaled_dot_product_attention` | Attention no longer writes the $$T \times T$$ matrix back to GPU memory, see [the efficient inference post, Section 4](/deep-learning/en/efficient-inference/#sec-4) |
| Pad the vocabulary to 50304 | 50304 = 128 × 393, and the 47 extra tokens never appear | CUDA kernels are more efficient for multiples of powers of 2 |
| Gradient accumulation | Add up the gradients of several small batches and update once | A 500,000-token batch is possible even when GPU memory is short |
| Multi-GPU data parallelism (DDP) | Each GPU computes part of the batch, gradients are all-reduced | See [the large-scale training post, Section 5](/deep-learning/en/large-scale-training/#sec-5) |

> **Pitfalls**
>
> 1. **With gradient accumulation, divide the loss by the number of accumulation steps.** `F.cross_entropy` averages by default; if you simply call `backward()` on the losses of $$k$$ small batches, the gradient is $$k$$ times that of the large batch (exactly 4.000 times in the check in [Section 9.2](#92-the-complete-training-loop)).
> 2. **A tied parameter must appear in only one optimizer group.** When grouping by `dim()` it appears only once; if you group by module name, the same tensor may end up in two groups, and PyTorch raises an error.
> 3. **Call `model.eval()` during evaluation**, otherwise dropout is still active and the validation loss is too high; call `model.train()` again afterward.

## 10. Generation

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
    for _ in range(max_new_tokens):
        logits, _ = self(idx[:, -self.cfg.block_size:])  # drop the oldest tokens beyond T_max
        logits = logits[:, -1, :] / temperature              # take only the last position
        if top_k is not None:
            kth = torch.topk(logits, top_k).values[:, -1:]
            logits[logits < kth] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        if top_p is not None:
            sp, si = probs.sort(dim=-1, descending=True)
            sp[sp.cumsum(-1) - sp > top_p] = 0
            probs = torch.zeros_like(probs).scatter(-1, si, sp)
            probs = probs / probs.sum(-1, keepdim=True)
        idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
    return idx
```

For the meaning of each decoding strategy see [the LLM basics post, Section 6](/deep-learning/en/llm-basics/#6-generation-decoding-strategies). This implementation recomputes the whole preceding text at every step, so generating $$n$$ tokens costs $$O(n^2)$$ token forward passes. Real systems use a KV cache to store the K and V of the preceding text and compute only the new token at each step; for the implementation see [From GPT-2 to Llama, Section 7.1](/deep-learning/en/gpt2-to-llama/#sec-7.1).

## 11. Loading the official weights

Because the module names match the official checkpoint, loading the weights is basically copying by name. The one catch is that OpenAI's original implementation (written in TensorFlow, and Hugging Face copied its weight format) uses a layer called `Conv1D`. Despite the name, it is really a fully connected layer (a one-dimensional convolution with kernel size 1, which applies the same linear transformation at every position). Its weight has shape `[in, out]`, the opposite of `nn.Linear`'s `[out, in]`, so four kinds of matrices must be transposed:

```python
@classmethod
def from_pretrained(cls, name="gpt2"):
    from transformers import GPT2LMHeadModel
    sizes = {"gpt2": (12, 12, 768), "gpt2-medium": (24, 16, 1024),
             "gpt2-large": (36, 20, 1280), "gpt2-xl": (48, 25, 1600)}
    L, H, D = sizes[name]
    model = cls(GPTConfig(n_layer=L, n_head=H, n_embd=D))
    sd = model.state_dict()
    sd_hf = GPT2LMHeadModel.from_pretrained(name).state_dict()
    transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight",
                  "mlp.c_proj.weight")
    for k, v in sd_hf.items():
        if k.endswith(".attn.masked_bias") or k.endswith(".attn.bias"):
            continue                                   # saved causal masks, not parameters
        with torch.no_grad():
            sd[k].copy_(v.t() if k.endswith(transposed) else v)
    return model
```

> **Pitfalls**
>
> 1. **`c_attn.weight` is $$768 \times 2304$$, so the shape fails to match whether or not you transpose it, which is easy to notice; but `attn.c_proj.weight` is a $$768 \times 768$$ square matrix, and forgetting to transpose it raises no error**, the outputs are just all wrong. Transpose by name, and do not rely on "transpose when the shape is wrong".
> 2. In the Hugging Face checkpoint, `attn.bias` is not a bias but a lower-triangular mask buffer, and it must be skipped.

**Verification.** On a MacBook CPU (PyTorch 2.8, transformers 4.57), we load the official 124M weights with the `from_pretrained` above and run a forward pass on the same prompt, "Hello, I'm a language model,", through both our model and Hugging Face's own `GPT2LMHeadModel`. The whole process takes about 13 seconds:

| Check | Result |
|---|---|
| Parameter count | 124,439,808 |
| Maximum difference between the logits of the two implementations | **0.0** (identical bit for bit) |
| Whether the argmax at every position agrees | Yes |
| Loss on a piece of ordinary English | 3.22 nats / token |

Continuing the same prompt with this post's `generate` (top-k 50), two of the outputs:

```
Hello, I'm a language model, so I can make sense of this syntax and do other things.

In languages like Swift and C#, the last two operators are the most
```

```
Hello, I'm a language model, a tool, a kind of humanist. In this case, I'm just
a person who wants to give a new generation of students a new look
```

Bit-for-bit identical logits show that the structure, the module order, the approximation form of GELU, the $$\epsilon$$ of LayerNorm, weight tying and the transposes all match the official model.

## 12. Experiments: training a small GPT on Tiny Shakespeare

### 12.1 Setup

For how the data is prepared see [Section 8](#8-data-from-raw-text-to-training-batches). The data and the tokenizer are exactly the same as in [the LLM basics post, Section 9](/deep-learning/en/llm-basics/#9-experiments-tokenization-and-n-gram-language-models-on-tiny-shakespeare): Tiny Shakespeare, the first 90% for training (411,000 tokens) and the last 10% for validation (49,000 tokens), a byte-level BPE we trained ourselves, with a vocabulary of 1024. The model is the `GPT` class above, just with a small configuration:

| $$L$$ | $$h$$ | $$d$$ | $$T_{\max}$$ | Parameters | Batch | Steps | Dropout |
|---|---|---|---|---|---|---|---|
| 6 | 6 | 192 | 128 | 2.89M | 32 × 128 tokens | 2000 | 0.2 |

For the training recipe see [Section 9.1](#91-the-training-recipe), and batches are taken with random windows ([Section 8.4](#84-dataloader-taking-one-batch-per-step)); it takes about 18 minutes on a CPU (4 threads). The validation loss is computed on the whole validation set and converted to bits per character (bpc), so it can be compared directly with the n-gram model from the previous post.

![Training curves of the small GPT on Tiny Shakespeare](/deep-learning/assets/gpt2-from-scratch/train_curve.png)

### 12.2 Results

| Model | Parameters | Validation loss (nats / token) | Validation bpc |
|---|---|---|---|
| Uniform distribution ($$\ln 1024$$) | 0 | 6.93 | 4.44 |
| Best n-gram (BPE 2-gram, [the LLM basics post, Section 9.2](/deep-learning/en/llm-basics/#92-n-gram-language-model)) | Count table | | 2.63 |
| **Small GPT, 2000 steps** | 2.89M | **3.44** | **2.20** |

Rerunning with the complete script of [Section 9.2](#92-the-complete-training-loop), `train_gpt2.py --preset tiny --random_windows`, the validation loss at step 2000 is 3.437 (2.20 bpc), consistent with the table. This run was unexpectedly interrupted around step 1040, and we continued training from the checkpoint at step 1000 with `--resume`: the validation loss at step 1000 after resuming is exactly the same as before the interruption (3.6537), and then it decreases normally.

1. **The GPT overtakes the best n-gram between steps 300 and 400** (evaluated every 100 steps; the validation bpc is 2.65 at step 300 and 2.55 at step 400), and finally lowers the bits per character from 2.63 to 2.20, using about 16% fewer bits for the same text. An n-gram overfits as soon as it looks at a longer context (see [the neural network basics post, Section 8.1](/deep-learning/en/nn-basics/#81-underfitting-overfitting-and-generalization)); the GPT uses a context of 128 tokens, and its validation loss still keeps dropping. The difference is parameter sharing: similar contexts get similar representations, and combinations that never appeared in the training set can still get reasonable predictions.
2. **The training and validation losses are close** (about 3.26 and 3.44 at the end). The data is only 410,000 tokens, and the model went through it about 20 times; dropout 0.2 keeps overfitting small.
3. **It has not converged yet.** The validation loss is still slowly decreasing over the last few hundred steps, and more steps or a larger model could improve it further; here it stops at 2000 steps because of the CPU time limit.

Generating 150 tokens starting from "ROMEO:\n" (the beginning is shown):

**Temperature** (see [the LLM basics post, Section 6.3](/deep-learning/en/llm-basics/#63-temperature)) **0.8:**

```
ROMEO:
All the house, who is my bold, and fled draw's bound
To return to myself.

ROMEO:
Speak, I am not.

PARIS:
Sir, I will contraw thy servant!
Are you a gentlemen, I am a power,
```

**Temperature 1.0, top-p** (see [the LLM basics post, Section 6.4](/deep-learning/en/llm-basics/#64-top-k-and-top-p)) **0.9:**

```
ROMEO:
All the house with a grave as delivers,
Against thou shalt ready, but what I
Do God a wish for him; be call'd thee from
To so castivate: if that feelesses it knowled me?

LADY CAPULET:
To see how Edward?
```

**Temperature 0.3:**

```
ROMEO:
I am a little little, and nothing
As I am a mind of a boot;
And, as I am awake, as I may not be
Alas, that I could nothing, I'll not be
...
GLOUCESTER:
I'll not be so.

LADY ANNNNE:
I am not as I am not,
```

Compared with the n-gram samples in the previous post, the GPT has learned the **long-range format** of a play script: the character name on its own line ending with a colon, the lines broken like verse, and a blank line between characters. These patterns span dozens of tokens, which an n-gram with a context of 2–4 tokens cannot learn. The words still contain many misspellings and non-sentences (`contraw`, `feelesses`), which is the limit of 2.9M parameters and 410,000 tokens. The effect of temperature is also much clearer than with the n-gram: at 0.3, "I'll not" and "I am not" appear again and again and the text falls into repetition; at 1.0 with top-p the vocabulary is richer, but made-up words are more likely.

### 12.3 A counterexample: removing the causal mask

With the same model and recipe, we only change `is_causal=True` to `False` and train for 1000 steps (the orange curves in the figure):

- For the first 400 steps, the loss is almost the same as for the normal model: the model has not yet learned to "look at the next position";
- **Between steps 400 and 500, the training and validation losses suddenly drop from 3.4 to below 0.1**, and end at about 0.03. The model found a shortcut: the target $$x_{t+1}$$ at position $$t$$ is right there in the input, so it only needs to attend to it and copy it. The validation loss is also close to zero, because there is no mask during evaluation either, and the shortcut works just the same;
- **Generation fails completely.** All three sampling settings output only `ROMEO:\nROMEO:\nROMEO:...`. At generation time the "next token" of the last position does not exist yet, and all the model has learned is "copy the next position", not prediction.

This shows that **an abnormally low training loss is often information leakage rather than a strong model**. Its validation loss is also very low, so looking only at the validation loss will not reveal the problem; we must look at the generated text, or check the mask.

## 13. Reproducing the full GPT-2 124M

The small experiment in this post only shows that "the code is correct and it can learn". To really reproduce the results of GPT-2 124M, the code does not need to change; what is missing is data and compute:

| Item | What build-nanogpt / llm.c do |
|---|---|
| Data | FineWeb-Edu sample-10BT, cut with GPT-2's tokenizer into 100 shards of 100M tokens each ([Section 8](#8-data-from-raw-text-to-training-batches)) |
| Training amount | $$2^{19} \approx 520{,}000$$ tokens per step, 19073 steps in total, exactly one pass over 10 billion tokens |
| Learning rate | Peak $$6\times10^{-4}$$, 715 warmup steps, cosine decay to $$6\times10^{-5}$$ |
| Compute | $$6ND \approx 6 \times 1.24\times10^8 \times 10^{10} \approx 7.5\times10^{18}$$ FLOPs ([Eq. (6) in the LLM basics post](/deep-learning/en/llm-basics/#eq-6)) |
| Hardware and time | About 1.5 hours on 8 A100s (llm.c reports about 90 minutes, about 20 US dollars in the cloud) |
| Evaluation | Validation loss, and accuracy on the HellaSwag commonsense reasoning benchmark; the reproduced model matches and exceeds the original GPT-2 124M on HellaSwag |

That it can catch up with the original using less data is mainly because the data quality of FineWeb-Edu is higher than that of WebText in 2019.

**Running with this post's script on a single RTX 3080 (10 GB).** `--preset gpt2-124m` is the recipe in the table above:

```bash
cd code/llm
pip install torch numpy tiktoken datasets
python prepare_data.py fineweb          # download + tokenize, about 20 GB of token files
python train_gpt2.py --data ../data/fineweb_gpt2 --preset gpt2-124m --B 8 --compile
# after an interruption, add --resume to continue training
```

A few estimates:

1. **GPU memory.** The parameters, gradients and the two AdamW moments are all fp32, in total $$124\text{M} \times 16$$ bytes ≈ 2 GB. Activations grow linearly with $$B$$. A rough estimate: the activations of the 12 blocks are about 5 GB at $$B = 16$$; the logits have $$B \times T \times V = 16 \times 1024 \times 50304 \approx 8.2\times10^8$$ numbers, so the bf16 logits themselves take about 1.6 GB at 2 bytes each, the fp32 copy made when computing the cross-entropy (see [the neural network basics post, Section 4.2](/deep-learning/en/nn-basics/#42-cross-entropy-and-one-hot)) takes about 3.3 GB at 4 bytes each, and the fp32 gradient of the same size in the backward pass is another 3.3 GB. These items come to about 8 GB, for a total of about 13 GB, which exceeds the memory of a 3080. At $$B = 8$$ it is about 7 GB, which together with the 2 GB of state just fits. If it does not fit, use `--B 4`, and the number of gradient accumulation steps doubles automatically (64 at $$B = 8$$, 128 at $$B = 4$$); the effective batch of each step and the training result stay the same, just slower.
2. **Disk.** The token files are 10 billion × 2 bytes = 20 GB, and the Hugging Face download cache takes tens of GB more, which can be deleted after tokenization.
3. **Time.** The bf16 throughput of a 3080 is about one fifth of an A100's. Extrapolating from about 1.5 hours on 8 A100s, one 3080 needs two to three days to go through 10 billion tokens. Running only a tenth of it (`--max_steps 1900`) gives, in a few hours, a small model that can write fluent English.

Two things this post's script does not include: multi-GPU data parallelism (DDP, launched with `torchrun`, see build-nanogpt [[4]](#ref-4) and [the large-scale training post, Section 5](/deep-learning/en/large-scale-training/#sec-5)), and the HellaSwag evaluation (`hellaswag.py` in build-nanogpt). A single-GPU run does not need the former; the latter only affects evaluation, not training.

## 14. Summary

| Part | Implementation points | Corresponding formula or number |
|---|---|---|
| Embedding | Token embedding + learnable position embedding | [Eq. (1)](#eq-1); `wpe` has only 1024 positions |
| Attention | One `c_attn` computes Q, K and V; `view` then `transpose` to split heads; `is_causal=True` | [Eq. (2)](#eq-2); scaling $$\sqrt{d_h}$$ |
| MLP | $$d \to 4d \to d$$, tanh approximation of GELU | |
| Block | pre-LN, two residual connections | [Eq. (3)](#eq-3) |
| Output | Final LayerNorm; `lm_head` and `wte` share weights | 124,439,808 parameters |
| Initialization | std 0.02; `c_proj` further multiplied by $$1/\sqrt{2L}$$ | Initial loss about $$\ln V = 10.8$$ |
| Data | `<\|endoftext\|>` before each document, concatenated into one token stream; uint16 shards; non-overlapping validation set; take $$BT+1$$ tokens offset by one | 10 billion tokens = 20 GB |
| Training | AdamW (0.9, 0.95), decay only matrices; warmup + cosine; gradient clipping 1.0 | $$C \approx 6ND$$ |
| Training script | Gradient accumulation (loss divided by the number of steps), bf16 autocast, evaluation on a fixed validation set, periodic generation, checkpoints store the optimizer and data position | $$2^{19}$$ tokens per step |
| Generation | Truncate to $$T_{\max}$$, temperature, top-k, top-p | |
| Official weights | Four kinds of Conv1D matrices must be transposed; skip the mask buffers | |

## 15. Self-check

1. In one forward pass of GPT-2, where does the tensor shape change? Why is everything else just additions at width $$d$$?
2. When splitting attention into heads, why do we first `view(B, T, h, d_h)` and then `transpose(1, 2)`? What happens if we do it the other way around?
3. Why is the attention scaling factor $$\sqrt{d_h}$$?
4. In a pre-LN block, where does LayerNorm act? Is the residual stream itself ever normalized?
5. Why does weight tying save parameters? How do we share correctly in code? What should we watch out for when counting parameters?
6. Why should the projection layers that write back into the residual stream be initialized with an extra factor of $$1/\sqrt{2L}$$?
7. What should the loss of a freshly initialized GPT-2 be? Why is the loss of the untrained model already low when we forget the offset?
8. Why concatenate all documents into one long sequence instead of padding each document to 1024 separately? What does `<|endoftext|>` do?
9. Why are token files stored as uint16? When is it not enough?
10. Why take random windows on Tiny Shakespeare, while sequential reading is fine on FineWeb-Edu?
11. Why does AdamW decay only matrices and not biases and LayerNorm? Why is $$\beta_2$$ 0.95?
12. How should the loss be handled with gradient accumulation? Why does training in bf16 not need a `GradScaler`?
13. When resuming from a checkpoint, what must the checkpoint store besides the model weights?
14. Which matrices must be transposed when loading the official weights? Why can we not decide by "transpose when the shape does not match"?
15. By how much does the small GPT beat the best n-gram on the validation set? Where does the improvement come from?
16. After removing the causal mask, what happens to the training loss and to the generated text? Why?

<details markdown="1">
<summary>Answers</summary>

1. Inside attention (split into heads as $$[B, h, T, d_h]$$, attention scores $$[B, h, T, T]$$), the MLP hidden layer ($$4d$$), and the final logits ($$V$$). The output of every other sublayer is added back to the residual stream, so it must keep width $$d$$.
2. In the output of `c_attn`, the $$d_h$$ dimensions of one head are adjacent, so we must `view` first to cut them into a group, and then move the head dimension to the front. Calling `view(B, h, T, d_h)` directly gives the right shape, but mixes data from different positions and different heads.
3. The variance of the dot product $$q^\top k$$ is proportional to the vector dimension, and here the vectors are the $$d_h$$-dimensional vectors of each head; dividing by $$\sqrt{d_h}$$ keeps the variance of the scores near 1, so the softmax (see [the neural network basics post, Section 4.1](/deep-learning/en/nn-basics/#41-logits-and-softmax)) does not saturate too early.
4. It acts only on the input of the sublayers (attention and MLP); from the input up to the last LayerNorm the residual stream is never normalized, and is a pure addition path.
5. The input embedding and the output layer are both $$V \times d$$, and after sharing only one copy is stored (GPT-2 small saves 38.6M). In code, make the `weight` of the two modules point to the same `Parameter`; when counting parameters, use `model.parameters()`, which returns a shared tensor only once.
6. Each block adds two terms to the residual stream, so $$L$$ layers add $$2L$$ terms, and the variance accumulates linearly with depth; shrinking the initial weights of these layers by a factor of $$\sqrt{2L}$$ makes the variance after summing independent of the number of layers.
7. About $$\ln 50257 \approx 10.8$$. With weight tying, the score the output gives to token $$j$$ is the inner product of the hidden vector with $$W_E[j]$$, and the hidden vector already contains the embedding of the input token, so "predicting the input itself" naturally scores higher.
8. Documents have different lengths, and padding each separately makes short documents waste a lot of computation; after concatenation every window consists of real tokens. `<|endoftext|>` marks document boundaries and tells the model that what came before is unrelated to what follows; during generation it can also be used as the prompt for "start a new document".
9. All GPT-2 ids are below 65536, so uint16 takes only 2 bytes per token, and 10 billion tokens are 20 GB, against 80 GB with int64. When the vocabulary exceeds 65536 (such as Llama 3's 128K), we need uint32.
10. Tiny Shakespeare is one whole play script in order, and a step of the small experiment has only 4096 tokens, so with sequential reading a batch comes entirely from the same scene and the gradients of neighboring steps are highly correlated (validation loss 4.46 at step 300, against 4.21 with random windows). The documents of FineWeb-Edu are already shuffled, and a step of about 500,000 tokens covers several hundred documents, so a sequentially read batch is already diverse enough, and it also guarantees that every token is trained on exactly once per epoch.
11. Biases and LayerNorm parameters are one-dimensional and few, and decaying them only limits the model's ability to shift and scale, without acting as regularization. $$\beta_2 = 0.95$$ lets the second-moment estimate forget old gradients faster, so the update size returns to normal faster after a gradient spike, and large-model training is more stable.
12. Divide the loss of each small batch by the number of accumulation steps before `backward()`, so that the accumulated gradient equals the average gradient of the large batch (if we forget to divide, the gradient is $$k$$ times as large). bf16 has as many exponent bits as fp32, so the same numeric range, and small gradients do not underflow to zero; fp16 has a small exponent range, which is why it needs a `GradScaler` to scale the loss up and back down.
13. The optimizer state (AdamW's first and second moments), the current step (the learning rate schedule must continue from it), the DataLoader position and RNG state (so we do not repeat data already seen), and the global RNG state. If we store only the weights, resuming is like switching to a different optimizer and warming up again (see [the neural network basics post, Section 7.2](/deep-learning/en/nn-basics/#72-learning-rate-schedules)).
14. The weights of `attn.c_attn`, `attn.c_proj`, `mlp.c_fc` and `mlp.c_proj` (the original implementation uses Conv1D, with shape `[in, out]`). `attn.c_proj` is a square matrix, and not transposing it raises no error but gives wrong outputs, so we must transpose by name.
15. The validation set goes from 2.63 bpc down to 2.20 bpc. An n-gram can only count contexts it has seen, and overfits once the context gets long; the GPT maps similar contexts to similar representations through parameter sharing, can use a context of 128 tokens without overfitting, and learns long-range formats such as character names and verse lines.
16. The first few hundred steps are normal, and then the training and validation losses suddenly drop to nearly zero: the target $$x_{t+1}$$ is in the input, and the model learns to copy it directly. There is no mask during validation either, so the validation loss is also low. At generation time the last position has no next token to copy, and the model only outputs repeated fragments.

</details>

## 16. Key takeaways

- GPT-2 = token embedding + position embedding → $$L$$ pre-LN blocks (causal self-attention + MLP, one residual connection each) → final LayerNorm → an output layer that shares weights with the embedding.
- It uses the same module names as the official checkpoint, and the parameter count is exactly **124,439,808**; the four sizes change only $$L$$, $$h$$ and $$d$$.
- Attention: one linear layer computes Q, K and V, `view` then `transpose` splits the heads, and `F.scaled_dot_product_attention(is_causal=True)` takes care of the mask and the scaling.
- Initialization: std 0.02, with the projection layers that write back into the residual stream multiplied by another $$1/\sqrt{2L}$$; the initial loss should be close to $$\ln V$$, and if not, check the implementation first.
- Data: put `<|endoftext|>` before each document, concatenate into one token stream, and save as uint16 shards; the validation set does not overlap with the training set; the DataLoader takes $$BT+1$$ tokens, with `x` and `y` offset by one. A single ordered document (Tiny Shakespeare) needs random windows.
- Training script: divide the loss by the number of accumulation steps with gradient accumulation; bf16 autocast does not need a `GradScaler`; evaluate on fixed validation tokens; the checkpoint must store the optimizer state, the step and the data position.
- Training recipe: inputs and targets offset by one; AdamW $$(0.9, 0.95)$$, decaying only matrices; warmup + cosine; gradient clipping 1.0. On a GPU, add mixed precision, `torch.compile`, FlashAttention (see [the efficient inference post, Section 4](/deep-learning/en/efficient-inference/#sec-4)) and gradient accumulation.
- When loading the official weights, transpose the four kinds of Conv1D matrices by name.
- Experiment: the 2.9M-parameter small GPT trained on Tiny Shakespeare for 18 minutes on a CPU reaches 2.20 bpc on the validation set, better than the best n-gram (2.63), and learns the long-range format of a play script; after removing the causal mask the loss drops to 0.03 yet generation only repeats, showing that an abnormally low loss is often information leakage.
