---
date: 2026-11-28 20:31:00 -0800
tags: [Transformer, GPT, Sampling, LLM]
keywords: >-
  large language model, language modeling, next-token prediction, chain rule, cross-entropy, perplexity, bits per character, tokenization, BPE, byte-level BPE, GPT-2 regex, decoder-only Transformer, causal mask, pre-LN, weight tying, parameter count, FLOPs, 6ND, greedy decoding, beam search, temperature, top-k, top-p, nucleus sampling, scaling laws, Chinchilla, in-context learning, SFT, RLHF, reward model, PPO, DPO, n-gram.
summary: >-
  The basics of LLMs (large language models): why a language model is just "predict the next token," and how cross-entropy and perplexity measure it; how BPE splits text into tokens (with a from-scratch implementation); the causal mask, structure, parameter count and compute of a decoder-only Transformer; decoding strategies such as temperature, top-k and top-p; scaling laws and Chinchilla's "about 20 tokens per parameter"; and how SFT, RLHF and DPO turn a pretrained model into a chat assistant. Includes small BPE and n-gram experiments on Tiny Shakespeare.
layout: note
lang: en
title: "LLM basics: from next-token prediction to a chat assistant"
description: "LLM fundamentals: next-token prediction, cross-entropy and perplexity, BPE tokenization from scratch, decoder-only Transformers with causal masks, parameter and FLOP counts, decoding strategies, scaling laws, and post-training with SFT, RLHF and DPO."
---

<style>
.llm-fig{margin:1.4em 0}
.llm-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.llm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.llm-fig svg .sm{font-size:11.5px;fill:#667085}
.llm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# LLM basics: from next-token prediction to a chat assistant

LLMs (large language models) such as ChatGPT, Claude and Llama do one thing, when you strip everything else away: **given the text so far, predict a probability distribution over the next token**. Sample one token from that distribution, append it to the input, predict the next one, and repeat. That loop produces an answer.

The objective looks simple, but to predict well the model has to "know" grammar, facts, reasoning and the patterns of conversation. GPT-2 [[1]](#ref-1) and GPT-3 [[2]](#ref-2) found that if you apply this objective to a large enough Transformer (see [the Transformer post, Section 3.1](/deep-learning/en/transformer-study/#31-the-transformer-flow-chart)) and enough text, abilities such as translation, question answering and code writing appear, even though the model was never trained on any of them separately.

This post walks through every step of that route: how text becomes tokens, what the model looks like, how it is trained and sampled, how large the model and data should be, and how a model that "continues text" becomes an assistant that "follows instructions." The next post, [the GPT-2 post](/deep-learning/en/gpt2-from-scratch/), writes this model out in full and trains it.

## References

This post is based mainly on the GPT-2 [[1]](#ref-1) and GPT-3 [[2]](#ref-2) papers. Tokenization follows BPE [[3]](#ref-3), model sizing follows Chinchilla [[4]](#ref-4), and post-training follows InstructGPT [[5]](#ref-5). Specific sources are cited in the text as [n]; other papers are linked where they are used.

- <a id="ref-1"></a>**[1] Main paper (GPT-2)**: Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. *Language Models are Unsupervised Multitask Learners*. OpenAI, 2019. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- <a id="ref-2"></a>**[2] Abilities that come with scale (GPT-3)**: Tom B. Brown et al. *Language Models are Few-Shot Learners*. NeurIPS 2020. [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)
- <a id="ref-3"></a>**[3] Subword tokenization (BPE)**: Rico Sennrich, Barry Haddow, Alexandra Birch. *Neural Machine Translation of Rare Words with Subword Units*. ACL 2016. [arXiv:1508.07909](https://arxiv.org/abs/1508.07909)
- <a id="ref-4"></a>**[4] How big the model and data should be (Chinchilla)**: Jordan Hoffmann et al. *Training Compute-Optimal Large Language Models*. NeurIPS 2022. [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
- <a id="ref-5"></a>**[5] From language model to assistant (InstructGPT)**: Long Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
- <a id="ref-6"></a>**[6] Clearly written tutorials and code**: Andrej Karpathy's [minbpe](https://github.com/karpathy/minbpe) (BPE tokenization), [nanoGPT](https://github.com/karpathy/nanoGPT) and [build-nanogpt](https://github.com/karpathy/build-nanogpt) (reproducing GPT-2), and the accompanying video course *Neural Networks: Zero to Hero*.

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background | An introduction that starts from "predict the next token": what a language model is, why n-grams are not enough, and how the post unfolds |
| 2 | Notation | |
| 3 | Language modeling | The training objective is the cross-entropy of predicting the next token at every position; one forward pass computes $$T$$ positions at once |
| 4 | Tokenization | BPE repeatedly merges the most frequent adjacent pair; GPT-2 uses byte-level BPE with a vocabulary of 50257 |
| 5 | Decoder-only Transformer | Causal mask; pre-LN block; about $$12Ld^2$$ parameters and about $$6ND$$ training FLOPs |
| 6 | Generation | Greedy, beam search, temperature, top-k, top-p |
| 7 | Scaling laws | Loss falls as a power law in parameters, data and compute; compute-optimal is about 20 tokens per parameter |
| 8 | From pretraining to an assistant | In-context learning; SFT; RLHF (reward model + PPO); DPO |
| 9 | Experiments | BPE and n-grams on Tiny Shakespeare |
| 10–12 | Summary, self-check, key takeaways | |

### Prerequisites

- **Transformer**: self-attention, multi-head attention, encoder and decoder, masks during training. See [the Transformer post, Section 3](/deep-learning/en/transformer-study/#3-the-transformer-architecture-and-its-flow). This post uses the **decoder** part ([Section 3.8](/deep-learning/en/transformer-study/#38-the-decoder-end-to-end)).
- **Cross-entropy and softmax**: a classification network outputs logits, softmax turns them into probabilities, and cross-entropy is the training loss. See [the neural network basics post, Section 4](/deep-learning/en/nn-basics/#4-output-layers-and-loss-functions).
- **Maximum likelihood, entropy and KL divergence**: see [the math foundations post, Section 7](/deep-learning/en/math-foundation/#7-information-theory-entropy-cross-entropy-and-kl-divergence) and [Section 8](/deep-learning/en/math-foundation/#8-maximum-likelihood-estimation).
- **Residual connections, LayerNorm, AdamW**: see [the neural network basics post, Section 10](/deep-learning/en/nn-basics/#10-residual-connections), [Section 11](/deep-learning/en/nn-basics/#11-normalization) and [Section 7](/deep-learning/en/nn-basics/#7-optimizers-and-learning-rates).

## 1. Background

Type "the weather today" on a phone, and the keyboard's suggestion bar offers "is nice" or "looks good." That is a language model in its simplest form: look at the words so far and guess what is most likely to come next. An LLM such as ChatGPT does the same thing, except that it can see thousands or tens of thousands of tokens of context, and its guesses are good enough to write essays, answer questions and write code. This section starts from that question. It explains why a goal as simple as "predict the next token" is enough, why the most naive approach does not get far, and how the rest of the post unfolds.

### 1.1 What is a language model

A **language model** assigns a probability $$p(x_1, \dots, x_T)$$ to a piece of text $$x_1, x_2, \dots, x_T$$. By the chain rule of probability (derived in [Section 3.1](#31-the-chain-rule)), this probability can always be split into a product of "next token" conditional probabilities: the probability of the first token, times the probability of the second given the first, times the probability of the third given the first two, and so on.

So any model that can answer "given the context $$x_{<t}$$, what is the probability of the next token $$x_t$$" gives us two things at once:

1. **Scoring**: how "natural" any piece of text is;
2. **Generation**: sample one token from $$p(x_1)$$, then one from $$p(x_2 \mid x_1)$$, and so on.

<figure class="llm-fig">
<svg viewBox="0 0 780 200" role="img" aria-label="Autoregressive generation: the context goes into the language model, which gives a distribution over the next token; the sampled token is appended to the context">
  <defs><marker id="bgar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#475467"/></marker></defs>
  <g fill="#f3f5f7" stroke="#667085">
    <rect x="20" y="70" width="52" height="30" rx="5"/><rect x="76" y="70" width="52" height="30" rx="5"/>
  </g>
  <text x="46" y="90" text-anchor="middle">the</text><text x="102" y="90" text-anchor="middle">cat</text>
  <text x="74" y="60" text-anchor="middle" class="sm">context x_&lt;t</text>
  <path d="M132 85 H180" stroke="#475467" marker-end="url(#bgar)"/>
  <rect x="184" y="62" width="130" height="46" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="249" y="82" text-anchor="middle">Language model</text><text x="249" y="99" text-anchor="middle" class="sm">outputs logits, softmax</text>
  <path d="M318 85 H366" stroke="#475467" marker-end="url(#bgar)"/>
  <g fill="#cfe0f7" stroke="#2f5d8a">
    <rect x="380" y="38" width="34" height="72"/><rect x="420" y="74" width="34" height="36"/><rect x="460" y="92" width="34" height="18"/><rect x="500" y="102" width="34" height="8"/>
  </g>
  <line x1="374" y1="110" x2="544" y2="110" stroke="#98a2b3"/>
  <g class="sm" text-anchor="middle"><text x="397" y="126">sat</text><text x="437" y="126">is</text><text x="477" y="126">ran</text><text x="517" y="126">…</text></g>
  <text x="462" y="30" text-anchor="middle" class="sm">p(x_t | x_&lt;t), a distribution over V tokens</text>
  <path d="M548 85 H596" stroke="#475467" marker-end="url(#bgar)"/>
  <rect x="600" y="62" width="70" height="46" rx="8" fill="#f8ece0" stroke="#b5651d"/><text x="635" y="90" text-anchor="middle">Sample</text>
  <path d="M674 85 H706" stroke="#475467" marker-end="url(#bgar)"/>
  <rect x="710" y="70" width="52" height="30" rx="5" fill="#e5f1e7" stroke="#3f7a4f"/><text x="736" y="90" text-anchor="middle">sat</text>
  <path d="M736 104 V170 H102 V104" stroke="#3f7a4f" fill="none" stroke-dasharray="5 4" marker-end="url(#bgar)"/>
  <text x="420" y="188" text-anchor="middle" class="sm">Append the sampled token to the context and predict the next one, until the end token</text>
</svg>
<figcaption>Autoregressive generation. At each step the language model answers a single question: given the context, what is the probability distribution of the next token? Sample one token, append it to the context, and repeat.</figcaption>
</figure>

A token here is the basic unit of text. It can be a character, a word, or a "subword" in between ([Section 4](#4-tokenization-turning-text-into-tokens)).

### 1.2 From n-grams to neural networks

Early language models were **n-grams**: they look only at the previous $$n-1$$ tokens and estimate probabilities from counts in the training corpus. The problem is that as the context grows, most combinations never appear in the corpus, so their probabilities cannot be estimated (see the experiment in [Section 9.2](#92-n-gram-language-model)). Neural language models solve this with parameter sharing: similar contexts get similar representations, so combinations never seen before can still generalize. The Transformer lets the context grow to thousands or even millions of tokens.

### 1.3 How the post unfolds

The whole route can be seen as a pipeline. Text is first **tokenized** into a token sequence ([Section 4](#4-tokenization-turning-text-into-tokens)). The tokens go into a **decoder-only Transformer**, which outputs a distribution over the next token ([Section 5](#5-decoder-only-transformer)). During training, cross-entropy maximizes the probability of real text ([Section 3](#3-language-modeling-predicting-the-next-token)); during generation, we sample from the distribution ([Section 6](#6-generation-decoding-strategies)). On top of this, **scaling laws** answer how large the model and data should be ([Section 7](#7-scaling-laws-how-big-should-the-model-and-data-be)), and **SFT, RLHF and DPO** turn a model that "continues text" into an assistant that follows instructions ([Section 8](#8-from-a-pretrained-model-to-a-chat-assistant)). Finally, a small tokenization and n-gram experiment on Tiny Shakespeare ([Section 9](#9-experiments-tokenization-and-n-gram-language-models-on-tiny-shakespeare)) closes the post.

After reading this post, you should be able to answer these questions: why the training loss of a language model is just the per-position cross-entropy, and what its initial value should be; how BPE splits text into tokens, and what quirks tokenization causes; how to estimate the parameter count and training compute of a GPT; how temperature, top-k and top-p change sampling; in what proportion model and data should grow; and how a pretrained model becomes a chat assistant step by step.

## 2. Notation

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$V$$ | Vocabulary size (50257 for GPT-2) | `vocab_size` | |
| $$x_1, \dots, x_T$$ | Token sequence, $$x_t \in \{0, \dots, V-1\}$$ | `idx` | `[B, T]` |
| $$x_{<t}$$ | All tokens before position $$t$$ | | |
| $$T$$ | Sequence length, at most the context length $$T_{\max}$$ | `T`, `block_size` | |
| $$B$$ | Batch size | `B` | |
| $$d$$ | Hidden dimension, the $$d_{model}$$ of the original paper (768 for GPT-2 small) | `n_embd` | |
| $$L$$ | Number of Transformer blocks | `n_layer` | |
| $$h$$ | Number of attention heads | `n_head` | |
| $$d_h = d/h$$ | Dimension per head, the $$d_k$$ of the Transformer post | | |
| $$x$$ (no subscript) | Residual stream, the input and output of each block | `x` | `[B, T, d]` |
| $$z_t \in \mathbb{R}^V$$ | Logits output at position $$t$$ | `logits` | `[B, T, V]` |
| $$p_\theta(x_t \mid x_{<t})$$ | The model's predicted distribution over the next token, $$= \mathrm{softmax}(z_{t-1})$$ | | |
| $$N$$ | Number of model parameters. Kaplan's scaling law excludes embeddings; this post uses the total parameter count when estimating with $$6ND$$ | | |
| $$D$$ | Total number of training tokens | | |
| $$C$$ | Training compute (FLOPs) | | |
| $$\tau$$ | Sampling temperature | `temperature` | |

**Indexing convention.** The output $$z_t$$ at position $$t$$ is used to predict the **next** token $$x_{t+1}$$. This is the easiest place to make a mistake when implementing a language model ([Section 3.3](#33-parallel-training-one-forward-pass-computes-t-losses)). Before $$x_1$$ there is also a start token $$x_0$$ (BOS; GPT-2 uses `<|endoftext|>`), so for $$t = 1$$ we use its output $$z_0$$.

## 3. Language modeling: predicting the next token

The training objective of a language model is to give real text as high a probability as possible. This section shows that this objective is exactly the per-position cross-entropy, and why a Transformer can compute the loss at all positions in a single forward pass.

### 3.1 The chain rule

<span id="eq-1"></span>

$$
p_\theta(x_1, \dots, x_T) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})
\tag{1}
$$

This step involves no approximation: any distribution over sequences can be factored this way. The model design only decides how the conditional probability $$p_\theta(x_t \mid x_{<t})$$ is computed. An n-gram looks only at the most recent $$n-1$$ tokens, an RNN (see [the neural network basics post, Section 13.2](/deep-learning/en/nn-basics/#132-rnn)) compresses the context into a fixed-length vector, and a Transformer attends directly to all tokens in the context.

### 3.2 Training objective: cross-entropy and perplexity

Maximum likelihood means maximizing the log probability of the training text. Take the negative log of [Eq. (1)](#eq-1) and average over positions:

<span id="eq-2"></span>

$$
\mathcal{L}(\theta) = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})
\tag{2}
$$

Each term is the cross-entropy of a $$V$$-class classification problem whose correct answer is the real next token. So in code, training a language model is just `F.cross_entropy(logits, targets)`, no different from image classification.

Two commonly used derived metrics:

<span id="eq-3"></span>

$$
\mathrm{PPL} = e^{\mathcal{L}},\qquad
\mathrm{bpc} = \frac{\mathcal{L}\cdot(\text{number of tokens})}{\ln 2\cdot(\text{number of characters})}
\tag{3}
$$

- **Perplexity** (PPL): the equivalent "number of candidates per step."
- **Bits per character** (bpc): converts the loss to bits and divides by the number of characters rather than tokens. Different tokenizers produce tokens of different lengths, so the per-token loss cannot be compared directly; once converted to a per-character figure, it can ([Section 9](#9-experiments-tokenization-and-n-gram-language-models-on-tiny-shakespeare)).

#### Worked example

Suppose the model assigns the following probabilities to the three tokens of "the cat sat":

$$
p(\text{the}) = 0.05,\quad p(\text{cat} \mid \text{the}) = 0.01,\quad p(\text{sat} \mid \text{the cat}) = 0.2
$$

1. **Probability of the whole sentence**: $$0.05 \times 0.01 \times 0.2 = 10^{-4}$$.
2. **Average negative log-likelihood** (the cross-entropy loss per token): $$-\frac{1}{3}\ln 10^{-4} = \frac{9.21}{3} = 3.07$$ nats. A nat is a unit of information: information computed with the natural logarithm $$\ln$$ is measured in nats, and information computed with $$\log_2$$ is measured in bits, with $$1\ \text{nat} = 1/\ln 2 \approx 1.44$$ bits. PyTorch's cross-entropy uses the natural logarithm, so the losses in training logs are in nats.
3. **Perplexity**: $$e^{3.07} = 21.5$$. We can read this as "at each position the model is, on average, guessing among 21.5 equally likely candidates."
4. **For comparison, a model that knows nothing.** If the vocabulary has $$V = 50257$$ tokens (the size of GPT-2's), and the model assigns $$1/V$$ to every token, the loss is $$\ln 50257 = 10.82$$ and the perplexity is 50257. A freshly initialized language model should have a loss close to this value, which is the first signal for checking that an implementation is correct.

#### Running it in code

Use a character-level bigram model (looking only at the previous character) to count frequencies, compute the loss and generate text:

```python
import torch

text = "hello world. hello there. how are you? " * 50
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
ids = torch.tensor([stoi[c] for c in text])

# Count "previous char -> next char" pairs, add 1 smoothing, normalize to a table
counts = torch.ones(V, V)
counts.index_put_((ids[:-1], ids[1:]), torch.ones(len(ids) - 1), accumulate=True)
P = counts / counts.sum(1, keepdim=True)          # P[a, b] = p(next is b | current is a)

nll = -P[ids[:-1], ids[1:]].log().mean()          # average cross-entropy per character
print(f"loss {nll:.3f} nats, perplexity {nll.exp():.2f}, "
      f"uniform {torch.log(torch.tensor(V)):.3f}")

g = torch.Generator().manual_seed(0)
x = [stoi["h"]]
for _ in range(40):                                # generate: sample one, append, repeat
    x.append(torch.multinomial(P[x[-1]], 1, generator=g).item())
print("".join(chars[i] for i in x))
```

The loss is far below the uniform value $$\ln V$$, and the generated text looks right locally but has no long-range structure. Replace the "table lookup" with a Transformer that takes the whole context as input, and you have GPT.

### 3.3 Parallel training: one forward pass computes $$T$$ losses

**Teacher forcing.** During training, the context $$x_{<t}$$ used to predict token $$t$$ consists of the **real** tokens from the training text, not tokens the model generated in earlier steps. It is as if a teacher stood beside the student and handed over the correct answer at every step, which is why this is called teacher forcing. Its advantage is that the input at every position is fixed, so there is no need to wait for the previous step to finish generating, and the loss at each position can be computed independently. The cost is that training and generation are not fully consistent: at generation time the context comes from the model itself, and once an earlier step goes wrong, the model faces a context it never saw in training, so errors can pile up (this is called exposure bias). In practice, when the model is large enough and the data is plentiful enough, the problem is not severe, so LLM pretraining all uses teacher forcing.

An RNN (recurrent neural network) also uses teacher forcing during training, but its hidden state has to be updated step by step, so step $$t$$ must wait for step $$t-1$$ to finish. A Transformer uses the **causal mask** ([Section 5.2](#52-causal-mask)) to guarantee that position $$t$$ can see only $$x_{\le t}$$, so a sequence of length $$T$$ yields $$T$$ predictions in one forward pass:

```python
# idx: a contiguous chunk of tokens, shape [B, T+1]
x, y = idx[:, :-1], idx[:, 1:]          # input and target are shifted by one
logits = model(x)                        # [B, T, V]; logits[:, t] depends only on x[:, :t+1]
loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))   # Eq. (2)
```

A sequence of 1024 tokens provides 1024 training examples, which is one reason Transformer language models train efficiently.

> **Pitfalls**
>
> 1. **Shift the input and the target by one.** `x = idx[:, :-1]`, `y = idx[:, 1:]`. Without the shift, the model can drive the loss toward zero just by copying the input to the output, and learns nothing.
> 2. **Do not leave out the causal mask.** Without the mask, position $$t$$ can see $$x_{t+1}$$, the training loss will be abnormally low, and at generation time the model cannot speak at all. When the training loss is far lower than expected, check the mask first.
> 3. **The initial loss should be close to $$\ln V$$.** About 10.8 with GPT-2's vocabulary. A clearly higher value means the output layer was initialized too large and the logits are overconfident.

## 4. Tokenization: turning text into tokens

The input to the model is a sequence of integers, so the first step is to split text into tokens and number them. How we split determines the vocabulary size and the sequence length, and also what the model is good and bad at.

### 4.1 Characters, words or subwords

| Split | Vocabulary size | Sequence length | Problem |
|---|---|---|---|
| Characters (or bytes) | Very small (bytes: only 256) | Very long | Attention cost grows with the square of the length; the model has to assemble words from letters itself |
| Words | Very large (hundreds of thousands), still has out-of-vocabulary words | Short | New words, typos and inflections all become `<unk>`; embeddings of rare words are poorly learned |
| **Subwords** (BPE, etc.) | Controllable (tens of thousands to over a hundred thousand) | Moderate | Common words are a single token, rare words split into several pieces, and any text can be represented |

Today's LLMs all use subwords. The most common algorithm is **BPE** (byte pair encoding) [[3]](#ref-3), which was originally a data compression algorithm.

### 4.2 Training BPE

Start from the smallest units (characters or bytes) and **repeatedly merge the most frequent adjacent token pair in the training corpus into a new token**, until the vocabulary reaches the target size:

1. Split the corpus into the smallest units; the vocabulary is all the smallest units;
2. Count the occurrences of all adjacent pairs;
3. Merge the most frequent pair $$(a, b)$$ into a new token $$ab$$, add it to the vocabulary, and record this merge rule;
4. Go back to step 2, until the vocabulary has $$V$$ tokens.

For example, suppose the corpus contains "low lower lowest newer newest" several times each. The first merge might be `w`+`e` → `we`, then `l`+`o` → `lo`, then ` `+`lo` → ` lo`, and finally ` lowest` as a whole becomes one token. The order of the merge rules is the order in which tokens are "born," and the same order is used when encoding new text.

```python
from collections import Counter

def merge(ids, pair, new_id):
    """Replace every adjacent occurrence of pair in the tuple ids with new_id."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id); i += 2
        else:
            out.append(ids[i]); i += 1
    return tuple(out)

def train_bpe(chunks, vocab_size):
    """chunks: pre-tokenized text pieces (see Section 4.3). Returns merges and vocab."""
    words = Counter(tuple(c.encode("utf-8")) for c in chunks)   # piece -> bytes, with counts
    merges, vocab = {}, {i: bytes([i]) for i in range(256)}
    for new_id in range(256, vocab_size):
        stats = Counter()
        for w, n in words.items():                # count pairs, weighted by piece counts
            for p in zip(w, w[1:]):
                stats[p] += n
        pair = max(stats, key=stats.get)          # the most frequent pair
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
        words = Counter({merge(w, pair, new_id): n for w, n in words.items()})
    return merges, vocab

def encode(chunk, merges):
    ids = tuple(chunk.encode("utf-8"))
    while len(ids) >= 2:                          # each time, merge the "earliest born" pair
        pair = min(zip(ids, ids[1:]), key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        ids = merge(ids, pair, merges[pair])
    return list(ids)

def decode(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
```

### 4.3 Byte-level BPE and GPT-2's pre-tokenization

GPT-2 [[1]](#ref-1) made two key choices:

- **Byte-level**: the smallest units are the 256 UTF-8 bytes rather than Unicode characters. Any text (Chinese, emoji, garbled bytes) can be represented losslessly, and there are never out-of-vocabulary tokens. GPT-2's vocabulary is 256 bytes + 50000 merges + 1 special token `<|endoftext|>` = **50257**.
- **Regex pre-tokenization**: first use a regular expression to split the text into pieces such as "words, numbers, punctuation, whitespace," and let BPE merge only inside a piece. Otherwise it would learn tokens like `dog.`, `dog!` and `dog?` that glue a word to punctuation, which wastes vocabulary. GPT-2's regex is

```python
import regex as re   # needs the regex library that supports \p{L}, not the standard re
GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
print(re.findall(GPT2_PAT, "Hello world, it's 2024!"))
# ['Hello', ' world', ',', ' it', "'s", ' 2024', '!']
```

Note that the space **goes together with the word after it**: `" world"` is one piece, so `"world"` and `" world"` are two different tokens.

### 4.4 What tokenization causes

Tokenization is not an unimportant preprocessing step. Many "strange" LLM behaviors come directly from it:

- **Counting letters in a word**: "strawberry" may be split into the three tokens `str`, `aw` and `berry`. The model sees three IDs rather than ten letters, so counting the r's is hard.
- **Arithmetic**: numbers are split into pieces of uneven length (`2024` may be one token while `2025` is two), so it is hard for the model to learn digit-by-digit operations. Newer tokenizers split numbers into single digits or groups of three digits.
- **Other languages cost more**: the vocabulary is learned mainly from English text, so the same meaning expressed in Chinese or other languages can take two or three times as many tokens as in English. The context fills up faster and inference costs more.
- **Whitespace sensitivity**: `"Hello"` and `" Hello"` are different tokens; an extra space at the end of a prompt can noticeably worsen the model's continuation.

> **Pitfalls**
>
> 1. **Encode in merge order, not by greedily looking for the longest token.** Merges learned first during training must also be applied first during encoding; otherwise the same text can get a different split from the one seen in training.
> 2. **Decode by joining the bytes first, then decoding UTF-8 as a whole.** A Chinese character takes 3 bytes and may be split across two tokens; decoding a single token on its own gives half a character.
> 3. **Special tokens do not take part in BPE.** A token such as `<|endoftext|>` must be recognized separately before pre-tokenization; otherwise the same string in user input would be treated as a control symbol.

## 5. Decoder-only Transformer

Almost all of today's LLMs are **decoder-only** Transformers: they keep only the decoder of the original Transformer, and drop the encoder and cross-attention (see [the Transformer post, Section 3.8.3](/deep-learning/en/transformer-study/#383-cross-attention)). This section covers its structure, and how to estimate the parameter count and compute. For a complete code implementation, see the next post, [the GPT-2 post](/deep-learning/en/gpt2-from-scratch/).

### 5.1 From encoder-decoder to decoder only

The original Transformer ([the Transformer post, Section 3](/deep-learning/en/transformer-study/#3-the-transformer-architecture-and-its-flow)) was designed for machine translation: the encoder reads the source-language sentence, and the decoder generates the target language autoregressively while looking at the encoder's output (cross-attention).

A language model has no "source sentence," only a single sequence, so it needs only the decoder, and cross-attention goes away with the encoder. GPT (2018) was the first to do this. BERT ([Devlin et al., 2018](https://arxiv.org/abs/1810.04805)), released the same year, took another route: it keeps only the encoder, uses no causal mask, and is trained to guess words randomly masked out of a sentence (masked LM). Every position can see context on both the left and the right, which suits understanding tasks such as classification and extraction, but it does not model "the next token," so it cannot be used directly to generate text. What later experience showed is that the decoder-only structure is the simplest: any task can be written as "given the beginning, continue the rest," and it is the least troublesome to scale up.

### 5.2 Causal mask

In self-attention, the attention score from position $$i$$ to position $$j$$ is $$q_i^\top k_j / \sqrt{d_h}$$ ($$d_h = d/h$$ is the dimension per head). The causal mask sets the scores with $$j > i$$ to $$-\infty$$, so their weights are zero after softmax:

<span id="eq-4"></span>

$$
\mathrm{Attn}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}} + M\right)V,\qquad
M_{ij} = \begin{cases} 0, & j \le i \\ -\infty, & j > i \end{cases}
\tag{4}
$$

<figure class="llm-fig">
<svg viewBox="0 0 780 340" role="img" aria-label="Causal mask and the structure of a decoder-only Transformer">
  <text x="150" y="16" text-anchor="middle" font-weight="600">Causal mask M (rows: query position i, columns: key position j)</text>
  <g transform="translate(40,52)">
    <g font-size="12">
      <text x="20" y="-6" class="sm" text-anchor="middle">The</text><text x="60" y="-6" class="sm" text-anchor="middle">cat</text><text x="100" y="-6" class="sm" text-anchor="middle">sat</text><text x="140" y="-6" class="sm" text-anchor="middle">on</text><text x="180" y="-6" class="sm" text-anchor="middle">the</text><text x="220" y="-6" class="sm" text-anchor="middle">mat</text>
    </g>
    <g>
      <rect x="0" y="0" width="40" height="40" fill="#cfe0f7" stroke="#fff"/>
      <rect x="0" y="40" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="40" y="40" width="40" height="40" fill="#cfe0f7" stroke="#fff"/>
      <rect x="0" y="80" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="40" y="80" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="80" y="80" width="40" height="40" fill="#cfe0f7" stroke="#fff"/>
      <rect x="0" y="120" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="40" y="120" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="80" y="120" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="120" y="120" width="40" height="40" fill="#cfe0f7" stroke="#fff"/>
      <rect x="0" y="160" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="40" y="160" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="80" y="160" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="120" y="160" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="160" y="160" width="40" height="40" fill="#cfe0f7" stroke="#fff"/>
      <rect x="0" y="200" width="240" height="40" fill="#cfe0f7" stroke="#fff"/>
      <path d="M40 0 H240 V200 H200 V160 H160 V120 H120 V80 H80 V40 H40 Z" fill="#f2f4f7"/>
      <rect x="0" y="0" width="240" height="240" fill="none" stroke="#98a2b3"/>
      <text x="170" y="60" class="sm" text-anchor="middle">−∞ (cannot see the future)</text>
      <text x="60" y="190" class="sm" text-anchor="middle">0 (visible)</text>
    </g>
    <g class="sm">
      <text x="-8" y="25" text-anchor="end">The</text><text x="-8" y="65" text-anchor="end">cat</text><text x="-8" y="105" text-anchor="end">sat</text><text x="-8" y="145" text-anchor="end">on</text><text x="-8" y="185" text-anchor="end">the</text><text x="-8" y="225" text-anchor="end">mat</text>
    </g>
    <text x="120" y="268" class="sm" text-anchor="middle">The output of row i predicts token i+1</text>
  </g>
  <g transform="translate(420,20)">
    <text x="170" y="2" text-anchor="middle" font-weight="600">decoder-only Transformer (GPT-2)</text>
    <rect x="70" y="270" width="200" height="30" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="170" y="290" text-anchor="middle">token embedding + position embedding</text>
    <rect x="40" y="95" width="260" height="160" rx="10" fill="none" stroke="#98a2b3" stroke-dasharray="4 3"/>
    <text x="292" y="112" class="sm" text-anchor="end">× L layers</text>
    <rect x="80" y="210" width="180" height="30" rx="6" fill="#e6eef6" stroke="#2f5d8a"/><text x="170" y="230" text-anchor="middle">LayerNorm → causal self-attention</text>
    <rect x="80" y="160" width="180" height="30" rx="6" fill="#f8ece0" stroke="#b5651d"/><text x="170" y="180" text-anchor="middle">LayerNorm → MLP (4d)</text>
    <text x="275" y="230" font-size="16">⊕</text><text x="275" y="180" font-size="16">⊕</text>
    <text x="300" y="205" class="sm">residual</text>
    <rect x="80" y="55" width="180" height="30" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="170" y="75" text-anchor="middle">Final LayerNorm</text>
    <rect x="80" y="12" width="180" height="30" rx="6" fill="#e5f1e7" stroke="#3f7a4f"/><text x="170" y="32" text-anchor="middle">LM head → logits [B, T, V]</text>
    <path d="M170 270 V242 M170 210 V192 M170 160 V122 M170 105 V87 M170 55 V44" stroke="#202124" fill="none"/>
    <text x="268" y="26" class="sm">Weights shared</text><text x="268" y="41" class="sm">with input embedding</text>
  </g>
</svg>
<figcaption>Left: the causal mask lets each position attend only to itself and earlier tokens. Right: the structure of GPT-2. Each block is "LayerNorm → sublayer → residual add," repeated L times.</figcaption>
</figure>

### 5.3 A block

GPT-2's block is **pre-LN** (see [the GPT-2 post, Section 5.2](/deep-learning/en/gpt2-from-scratch/#52-block-pre-ln-and-the-residual-stream)): LayerNorm goes before the sublayer, and the residual path has no normalization:

<span id="eq-5"></span>

$$
x \leftarrow x + \mathrm{Attn}\big(\mathrm{LN}_1(x)\big),\qquad
x \leftarrow x + \mathrm{MLP}\big(\mathrm{LN}_2(x)\big)
\tag{5}
$$

Here $$x$$ is the residual stream, with shape $$[B, T, d]$$ (no subscript, to distinguish it from the token $$x_t$$).

- **Attention**: $$h$$ heads, each with dimension $$d_h = d/h$$, with the causal mask;
- **MLP**: $$d \to 4d \to d$$, with GELU activation (see [the neural network basics post, Section 3.3](/deep-learning/en/nn-basics/#33-common-activation-functions));
- After all blocks comes one more LayerNorm, followed by the output layer (LM head): $$z = \mathrm{LN}_f(x)\,W_E^\top$$, which maps hidden vectors to $$V$$-dimensional logits.

**Why pre-LN rather than post-LN.** The original Transformer is post-LN: add first, then normalize, $$x \leftarrow \mathrm{LN}\big(x + \mathrm{Attn}(x)\big)$$. The two differ in whether there is a LayerNorm on the residual path:

- **post-LN**: the output of every block goes through another LayerNorm, so from layer 1 to layer $$L$$ the signal and the backpropagated gradient must pass through $$L$$ LayerNorms in a row. With many layers, the gradient reaching layers near the input is small and training is very unstable early on. It requires careful learning-rate warmup to get started; otherwise the loss diverges.
- **pre-LN**: LayerNorm acts only on the branch that feeds the sublayer, and the residual path itself is pure addition, $$x^{(L)} = x^{(0)} + \sum_\ell f_\ell(\cdot)$$. When we differentiate with respect to $$x^{(0)}$$, there is always an identity-matrix term, so the gradient can reach the bottom layers without decay (for this property of residual connections, see [the neural network basics post, Section 10](/deep-learning/en/nn-basics/#10-residual-connections)). The price is that the magnitude of the residual stream grows with depth, so a final LayerNorm $$\mathrm{LN}_f$$ is added after all blocks.

Almost all LLMs since GPT-2 use pre-LN, because it remains easy to train at dozens or hundreds of layers.

**Weight tying (see [the GPT-2 post, Section 6.1](/deep-learning/en/gpt2-from-scratch/#61-embeddings-weight-tying-and-the-forward-pass)).** The input token embedding $$W_E \in \mathbb{R}^{V \times d}$$ and the output layer use the same matrix: on input we take rows as vectors, and on output we take the inner product with each row to score tokens. In GPT-2 small it has 38.6 million parameters, 31% of the total. Sharing saves that many parameters, and usually works about as well.

### 5.4 Parameter count and compute

The parameters of one block (ignoring biases and LayerNorm): the attention matrices $$W_Q, W_K, W_V, W_O$$ total $$4d^2$$, and the two MLP layers total $$8d^2$$, for $$12d^2$$ in all. So

<span id="eq-6"></span>

$$
N \approx 12\,L\,d^2,\qquad C_{\text{train}} \approx 6\,N\,D,\qquad C_{\text{forward}} \approx 2N \text{ FLOPs / token}
\tag{6}
$$

**Why $$6ND$$.** In the forward pass each parameter takes part in one multiplication and one addition, so each token costs about $$2N$$ FLOPs. The backward pass computes one gradient for the activations and one for the weights, about 2 times the forward pass, so the total is $$6N$$ per token, multiplied by the number of training tokens $$D$$. This ignores the computation of the attention scores $$QK^\top$$, which is proportional to the context length and accounts for a small share when sequences are not very long.

**Working out GPT-2 small.** $$L = 12$$, $$d = 768$$, $$V = 50257$$, $$T_{\max} = 1024$$:

| Part | Parameters |
|---|---|
| Per block: $$12d^2 + 13d$$ (including biases and two LayerNorms) | 7,087,872 |
| 12 blocks | 85,054,464 |
| Token embedding $$V \times d$$ (shared with the output layer) | 38,597,376 |
| Position embedding $$T_{\max} \times d$$ | 786,432 |
| Final LayerNorm | 1,536 |
| **Total** | **124,439,808** |

This is where "GPT-2 124M" comes from. Train it on 10 billion tokens, with $$N$$ taken as the total parameter count including embeddings, and the compute is about $$6 \times 1.24\times10^8 \times 10^{10} \approx 7.5 \times 10^{18}$$ FLOPs. A single A100 has a BF16 peak (see [the large-scale training post, Section 3.2](/deep-learning/en/large-scale-training/#sec-3.2)) of about $$3\times10^{14}$$ FLOPs/s, so at 40% utilization this takes about 17 hours.

### 5.5 The scale of the GPT series

| Model | Year | Parameters | Layers $$L$$ | Dimension $$d$$ | Context | Training tokens |
|---|---|---|---|---|---|---|
| GPT | 2018 | 117 million | 12 | 768 | 512 | BooksCorpus (about 7000 books) |
| GPT-2 small | 2019 | 124 million | 12 | 768 | 1024 | WebText 40GB |
| GPT-2 XL | 2019 | 1.56 billion | 48 | 1600 | 1024 | WebText 40GB |
| GPT-3 | 2020 | 175 billion | 96 | 12288 | 2048 | 300 billion |

The four GPT-2 sizes (124 million, 355 million, 774 million and 1.56 billion parameters; for exact counts see [the background section of the GPT-2 post](/deep-learning/en/gpt2-from-scratch/#12-what-gpt-2-is)) have exactly the same structure and differ only in $$L$$, $$d$$ and $$h$$. From GPT-2 to modern models such as Llama, the main structure has not changed; the changes are concentrated in a few components: RoPE position encoding, RMSNorm, the SwiGLU activation, grouped-query attention (GQA), and longer context. These are explained and implemented one by one in [From GPT-2 to Llama](/deep-learning/en/gpt2-to-llama/).

## 6. Generation: decoding strategies

A trained model gives a probability distribution at each step. How we pick a token from that distribution has a large effect on the quality of the generated text. This section introduces the commonly used decoding strategies.

### 6.1 Autoregressive generation

```python
@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
    for _ in range(max_new_tokens):
        logits = model(idx[:, -T_max:])[:, -1, :]          # last position's prediction only
        logits = logits / temperature                       # Eq. (7)
        if top_k is not None:                               # keep only the top k tokens
            kth = torch.topk(logits, top_k).values[:, -1:]
            logits[logits < kth] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        if top_p is not None:                               # keep the smallest set reaching p
            sp, si = probs.sort(dim=-1, descending=True)
            drop = sp.cumsum(-1) - sp > top_p               # drop once earlier tokens exceed p
            sp[drop] = 0
            probs = torch.zeros_like(probs).scatter(-1, si, sp)
            probs = probs / probs.sum(-1, keepdim=True)
        nxt = torch.multinomial(probs, 1)                   # sample according to probs
        idx = torch.cat([idx, nxt], dim=1)
    return idx
```

Every generated token requires recomputing the entire context, and most of that computation is repeated. Real systems use a **KV cache** to store the K and V of the context, so each step computes only the new token. For the principle and implementation, see [From GPT-2 to Llama, Section 7.1](/deep-learning/en/gpt2-to-llama/#sec-7.1); for memory and system-level optimizations, see [the efficient inference post, Section 3](/deep-learning/en/efficient-inference/#sec-3).

### 6.2 Greedy and beam search

- **Greedy**: take the most likely token at each step. It is deterministic and fast, but easily falls into repetition ("I think that I think that...").
- **Beam search**: greedy looks only one step ahead, and may miss a sentence with higher overall probability because it chose the most likely word at the first step. Beam search keeps $$k$$ candidate sequences at the same time ($$k$$ is the beam width). At each step it extends every candidate by one token, giving $$k \times V$$ new sequences, ranks them by the sum of log probabilities over the whole sentence, and keeps only the best $$k$$; a candidate that reaches the end token is no longer extended. For example, with $$k = 2$$, after the first step we keep "The" and "A"; at the second step we pick the two highest-scoring sequences among all continuations of "The ..." and "A ...", and both may start with "A". It suits tasks with fairly determinate answers, such as translation and summarization. In open-ended generation the text tends to be bland and repetitive, because human-written text is not the single most probable one.

### 6.3 Temperature

Divide the logits by the temperature $$\tau$$ before softmax:

<span id="eq-7"></span>

$$
p_i = \frac{\exp(z_i / \tau)}{\sum_j \exp(z_j / \tau)}
\tag{7}
$$

$$\tau < 1$$ makes the distribution sharper (more conservative; $$\tau \to 0$$ is greedy), and $$\tau > 1$$ makes it flatter (more diverse, but also more prone to nonsense). For example, with logits $$(2, 1, 0)$$: at $$\tau = 1$$ the probabilities are $$(0.67, 0.24, 0.09)$$; at $$\tau = 0.5$$ they are $$(0.87, 0.12, 0.02)$$; at $$\tau = 2$$ they are $$(0.51, 0.31, 0.19)$$.

### 6.4 top-k and top-p

The problem with pure sampling is the **long tail**: the vocabulary has tens of thousands of tokens, each with a little probability, and together they add up to a lot. Occasionally an absurd token is sampled, and the text that follows goes off track.

- **top-k**: sample only among the $$k$$ most likely tokens. The drawback is that $$k$$ is fixed: when the distribution is sharp, tokens that should not be chosen get mixed into the $$k$$; when it is flat, reasonable candidates get cut.
- **top-p** (nucleus sampling, [Holtzman et al., 2019](https://arxiv.org/abs/1904.09751)): take the smallest set whose cumulative probability, summed from the largest down, just reaches $$p$$ (for example $$p = 0.9$$), and sample only within that set. The size of the set adapts automatically to the distribution. It is the most commonly used method today, usually combined with temperature.

> **Pitfalls**
>
> 1. **Apply temperature to the logits before softmax**, rather than raising the probabilities to a power and forgetting to renormalize.
> 2. **top-p keeps at least one token.** The `cumsum - sp > top_p` in the code above guarantees that the most likely token is always kept, even if its own probability already exceeds $$p$$.
> 3. **Truncate to the context length during generation.** The position embedding has only $$T_{\max}$$ entries, so beyond that the earliest tokens must be dropped (`idx[:, -T_max:]`).

## 7. Scaling laws: how big should the model and data be

With the same compute, should we train a larger model, or train a small model on more data? Scaling laws answer exactly this question.

### 7.1 Loss falls as a power law of scale

[Kaplan et al., 2020](https://arxiv.org/abs/2001.08361) observed over a very wide range that the test loss and the number of parameters $$N$$, the amount of data $$D$$ and the compute $$C$$ follow power laws (straight lines on log-log axes), as long as the other two factors are not the bottleneck:

<span id="eq-8"></span>

$$
L(N) \approx \Big(\frac{N_c}{N}\Big)^{\alpha_N},\qquad
L(D) \approx \Big(\frac{D_c}{D}\Big)^{\alpha_D}
\tag{8}
$$

**What a power law means.** Take logs of both sides: $$\log L = \alpha_N \log N_c - \alpha_N \log N$$, so on a plot with $$\log N$$ on the horizontal axis and $$\log L$$ on the vertical axis it is a straight line with slope $$-\alpha_N$$. The practical value of this line is **extrapolation**: fit the line using a batch of small models (a few million to a few hundred million parameters), and before spending real money on training, we can predict how low a loss a model one hundred times larger would reach. This is how labs decide the size of their next-generation models.

**What a small exponent means.** Kaplan fitted $$\alpha_N \approx 0.076$$ and $$\alpha_D \approx 0.095$$. Doubling the parameters multiplies the loss by only $$2^{-0.076} \approx 0.95$$, a drop of about 5%; to halve the loss, the parameters must be multiplied by $$2^{1/0.076} \approx 9000$$. This is why LLMs grew from hundreds of millions to hundreds of billions of parameters: steady progress takes orders of magnitude more investment.

On the other hand, the shape of the model (the ratio of depth to width, the number of heads) matters little over a wide range; what counts is mainly the total number of parameters.

### 7.2 Chinchilla: the compute-optimal ratio

**What is the problem.** Training compute is determined by [Eq. (6)](#eq-6): $$C \approx 6ND$$. With a fixed compute budget $$C$$, $$N$$ and $$D$$ trade off against each other: doubling the model halves the data we can feed it. A model that is too small cannot absorb that much knowledge; with too little data, a large model is not trained enough. Between the two extremes there is a ratio with the lowest loss.

Kaplan's conclusion suggested "as compute grows, mainly make the model bigger," which led to "large model, little data" setups such as GPT-3 (175 billion parameters, 300 billion tokens) and DeepMind's Gopher (280 billion parameters, 300 billion tokens). Chinchilla [[4]](#ref-4) redid the experiments more carefully. The most intuitive of them is called **IsoFLOP** analysis: fix several compute budgets, train a series of models of different sizes under each budget (the larger the model, the fewer the tokens), and plot the final loss against $$N$$. Every curve is U-shaped, and the bottom of the valley is the optimal $$N_{\text{opt}}$$ for that budget. Connecting the valley bottoms across budgets gives:

$$
N_{\text{opt}} \propto C^{0.5},\qquad D_{\text{opt}} \propto C^{0.5},\qquad D_{\text{opt}} \approx 20\,N_{\text{opt}}
$$

That is, parameters and data should grow **in the same proportion**, with **about 20 training tokens per parameter**. One main reason Kaplan's conclusion favored large models is that they used the same learning-rate schedule length for all models, so small models were not trained to their best when data was plentiful. The Chinchilla model (70 billion parameters, 1.4 trillion tokens), trained at the Chinchilla ratio with the same compute as Gopher, outperformed it across the board.

**Example.** The compute-optimal amount of data for GPT-2 small (1.24 × 10⁸ total parameters) is about $$20 \times 1.24 \times 10^8 \approx 25$$ hundred million tokens, that is, 2.5 billion. build-nanogpt trains it on 10 billion tokens, which goes beyond this ratio but yields a better small model.

### 7.3 Inference cost changes the ratio

"Compute-optimal" considers only training cost. Once a model is deployed it serves a huge number of requests, and inference cost is proportional to the parameter count, so the more economical choice is to **train a smaller model on far more than 20 times as much data**. For example, Llama 3 8B was trained on about 15 trillion tokens, nearly 100 times "20 per parameter." The loss still keeps falling, just more slowly.

## 8. From a pretrained model to a chat assistant

A pretrained model (base model) can only continue text: ask it a question, and it may go on to write more questions instead of answering. This section describes how to turn it into an assistant that understands instructions and gives answers that are useful and safe.

### 8.1 In-context learning

GPT-3 [[2]](#ref-2) found that a large enough base model can do a new task without any parameter update, just by being given a few examples in the input:

```
Translate English to French:
sea otter => loutre de mer
cheese => fromage
peppermint =>
```

This is called **in-context learning**. Giving $$k$$ examples in the prompt is called $$k$$-shot: writing only a task description with no examples is zero-shot, giving one is one-shot, and giving a few is few-shot. The "learning" here does not change any parameters; after the model reads the preceding lines, its conditional distribution over the next token simply changes.

**Why it appears.** The pretraining objective is only to predict the next token, but web pages already contain plenty of "lists in a repeated format": dictionaries, exercises with answers, Q&A pages. To predict this kind of text well, the model has to pick up the pattern from the first few lines and apply it to the next line. The larger the model, the stronger this ability: in the GPT-3 paper, small models gain almost nothing from examples, while the 175-billion-parameter model gains a lot.

**Where it fits in the whole pipeline.** In-context learning shows that pretraining has already learned a large number of tasks, and a suitable prompt is all it takes to "call them up." But writing prompts is laborious and the model does not always comply; also, a base model can only continue text, so when asked a question directly it may go on inventing more questions. Post-training (SFT, RLHF) exists so that the model understands instructions directly, without carefully designed examples.

### 8.2 Supervised fine-tuning (SFT)

For the complete implementation of SFT and DPO (chat templates, computing the loss only on the answer, DPO's derivation and training), see [Post-training in practice: SFT and DPO](/deep-learning/en/sft-dpo/#sec-5); this section covers only the ideas.

Collect demonstration data of "instruction → good answer" (usually tens of thousands to hundreds of thousands of examples, written by people or generated by a stronger model), and continue training with **exactly the same** next-token loss as pretraining. There are only two differences:

- The data is in a conversation format, with special tokens marking who is speaking, for example `<|user|> ... <|assistant|> ...`;
- **The loss is computed only on the answer part**; the prompt tokens contribute no loss (they are given and need not be learned as outputs).

After SFT, the model has learned to "answer as the assistant when it sees a user's question."

### 8.3 RLHF: continuing to optimize with human preferences

SFT can only imitate demonstrations, and differences such as "a more appropriate tone" or "not making up facts" are hard to write as demonstrations; people, however, can easily compare two answers and say which is better. RLHF (reinforcement learning from human feedback) uses exactly this comparison signal. In reinforcement learning terms, the language model is the **policy** $$\pi_\theta$$: the state is the prompt $$x$$ plus the text generated so far, the action is the next token, and once a complete answer $$y$$ is written, a reward $$r(x, y)$$ is given. InstructGPT's [[5]](#ref-5) RLHF has two steps:

| Step | What it does | Formula | Detailed explanation |
|---|---|---|---|
| 1. Reward model | People mark the better answer $$y_w$$ and the worse answer $$y_l$$ for the same prompt; the reward model $$r_\phi$$ is initialized from the SFT model, with the output layer replaced by a scalar, and trained with the Bradley–Terry loss | [Eq. (9)](#eq-9) | [the SFT and DPO post, Section 7.1](/deep-learning/en/sft-dpo/#sec-7.1) |
| 2. Reinforcement learning | Use PPO to maximize the reward, with a KL penalty to keep the policy from drifting too far from the SFT model $$\pi_{\text{ref}}$$ | [Eq. (10)](#eq-10) | [the GRPO post, Section 3](/deep-learning/en/grpo/#sec-3), [Section 4](/deep-learning/en/grpo/#sec-4) |

<span id="eq-9"></span>

$$
\mathcal{L}_{\text{RM}} = -\log\sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big),\qquad \sigma(z) = \frac{1}{1 + e^{-z}}
\tag{9}
$$

<span id="eq-10"></span>

$$
\max_\theta\ \mathbb{E}_{x,\ y \sim \pi_\theta}\big[r_\phi(x, y)\big] - \beta\,\mathrm{KL}\big(\pi_\theta(\cdot \mid x)\,\Vert\,\pi_{\text{ref}}(\cdot \mid x)\big)
\tag{10}
$$

- **The reward model** learns only the difference between the scores of two answers: people only need to compare rather than give absolute scores, and shifting all rewards by a constant does not change the result.
- **PPO (see [the GRPO post, Section 4](/deep-learning/en/grpo/#sec-4))**: the reward is not differentiable with respect to the parameters, so we use the policy gradient **(see [the GRPO post, Section 3](/deep-learning/en/grpo/#sec-3))**, which raises the probability of answers scoring above a baseline and lowers it for those below. The baseline is estimated by a value network (from actor-critic methods); PPO's own contribution is **clipping**, which limits how much the policy can change in each update.
- **The KL term** (for KL divergence see [the math foundations post, Section 7](/deep-learning/en/math-foundation/#7-information-theory-entropy-cross-entropy-and-kl-divergence)): the reward model is reliable only near its training data, and without a constraint the policy exploits its loopholes (such as answers getting longer and longer). This is called **reward hacking**.

The result for InstructGPT: people preferred the answers of the 1.3-billion-parameter RLHF model to those of the 175-billion-parameter GPT-3.

### 8.4 DPO: no reward model to train

RLHF has to maintain the policy, the reference model (see [the SFT and DPO post, Section 7.5](/deep-learning/en/sft-dpo/#sec-7.5)), the reward model and the value network, and PPO is not very stable either. DPO ([Rafailov et al., 2023](https://arxiv.org/abs/2305.18290)) showed that the optimal policy of [Eq. (10)](#eq-10) has a closed form, so the reward can be written as a function of the policy; substituting it back into [Eq. (9)](#eq-9), the reward model and reinforcement learning both disappear, leaving a single loss trained directly on preference pairs (see [the SFT and DPO post, Section 6.2](/deep-learning/en/sft-dpo/#sec-6.2)):

<span id="eq-11"></span>

$$
\mathcal{L}_{\text{DPO}} = -\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta\log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)
\tag{11}
$$

It has the same form as [Eq. (9)](#eq-9), except that the "reward" is replaced by the log-probability ratio between the policy and the reference model; training needs only forward passes of two models, and is as simple as supervised learning. For the derivation, the meaning of the gradient and a from-scratch implementation, see [the SFT and DPO post, Section 7](/deep-learning/en/sft-dpo/#sec-7).

### 8.5 Summary

| Stage | Data | Loss | What we get |
|---|---|---|---|
| Pretraining | Trillions of tokens of web pages, books, code | Cross-entropy of the next token | A base model that can continue text and has knowledge |
| SFT | Tens of thousands to hundreds of thousands of demonstration conversations | Same as above, computed only on the answer part | A model that answers in conversation format |
| RLHF / DPO | Preference pairs labeled by people (or models) | Reward model + PPO, or DPO | Answers that are more useful, better match human preferences, and are safer |

Almost all of the compute and knowledge comes from pretraining; post-training changes the "way of behaving." More recently, reasoning models also add reinforcement learning on verifiable tasks such as math and code to post-training, so that the model learns to write out a long chain of thought before answering (see [the GRPO post](/deep-learning/en/grpo/)).

## 9. Experiments: tokenization and n-gram language models on Tiny Shakespeare

The data is Tiny Shakespeare (Shakespeare's plays, 1.115 million characters), with the first 90% for training and the last 10% for validation. The tokenizer is the byte-level BPE of Section 4 of this post (with GPT-2's regex pre-tokenization), learned on the training set up to 4096 tokens; smaller vocabularies take a prefix of the merge list. With a vocabulary of 1024, the training set is 411,158 tokens and the validation set is 49,416 tokens (this is the tokenization used in [Section 12 of the GPT-2 post](/deep-learning/en/gpt2-from-scratch/#12-experiments-training-a-small-gpt-on-tiny-shakespeare)). All experiments take about 1 minute on a CPU.

![BPE vocabulary size and sequence length; training and validation loss of n-gram language models](/deep-learning/assets/llm-basics/bpe_ngram.png)

### 9.1 BPE

| Vocabulary size | 256 (raw bytes) | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| Tokens per character | 1.00 | 0.53 | 0.44 | 0.39 | 0.35 |

- **The first 256 merges shorten the sequence by nearly half**, and returns diminish after that: each merge saves only an increasingly rare combination.
- **The earliest merges learned** are, in order, ` t`, `he`, ` a`, `ou`, ` s`, ` m`, `in`, ` w`, `re`, `ha`, and the 11th is ` the`. Pre-tokenization keeps the space attached to the following word, so many tokens begin with a space.
- Splitting "ROMEO:\nBut, soft! what light through yonder window breaks?" with the 1024 vocabulary: `ROMEO` is a single token (a name that recurs throughout the plays), and so is ` what`, while ` yonder` is split into ` y`, `ond`, `er`, and ` breaks` into ` bre`, `ak`, `s`. Common words stay whole and rare words are split, which is exactly what BPE is designed to do.

### 9.2 n-gram language model

Estimate the probability of the next token from counts of the previous $$n-1$$ tokens (with 0.01 smoothing), and convert the loss to bits per character ([Eq. (3)](#eq-3)), so byte-level and BPE models can be compared directly.

| $$n$$ | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Byte-level, train | 4.77 | 3.54 | 2.75 | 2.18 | 1.88 | 1.74 |
| Byte-level, validation | 4.83 | 3.59 | 2.99 | **2.65** | 2.73 | 3.28 |
| BPE-1024, train | 3.40 | 2.14 | 1.45 | 1.33 | 1.32 | 1.34 |
| BPE-1024, validation | 3.65 | **2.63** | 2.84 | 3.44 | 3.85 | 4.07 |

1. **The longer the context, the lower the training loss, but the validation loss first falls and then rises.** The byte-level model is best on validation at $$n = 4$$ (looking at the previous 3 characters), and BPE is best at $$n = 2$$ (looking at the previous 1 token). For longer contexts, most combinations appear only once or twice in the training set; the model is just memorizing the training set, and on new combinations it can only guess through smoothing. This is the fundamental limitation of n-grams: **they cannot share statistics between similar contexts**.
2. **BPE lets the same $$n$$ cover longer text**: a BPE token is about 2.3 characters on average, so BPE's 2-gram is already about as good as the byte-level 4-gram. But BPE also has many more combinations, so overfitting (see [the neural network basics post, Section 8.1](/deep-learning/en/nn-basics/#81-underfitting-overfitting-and-generalization)) sets in earlier.
3. **The best n-gram is about 2.6 bpc.** In [Section 12 of the GPT-2 post](/deep-learning/en/gpt2-from-scratch/#12-experiments-training-a-small-gpt-on-tiny-shakespeare), a small GPT with 2.9 million parameters trained on the same data reaches 2.20 bpc on the validation set: a neural network generalizes from "contexts it has seen" to "similar contexts," which is exactly what an n-gram cannot do.

### 9.3 Sampling

Generate 60 tokens from "ROMEO:\n" with the BPE 4-gram model (falling back to the 2-gram for unseen contexts):

| Setting | Generated text (beginning) |
|---|---|
| $$\tau = 0.3$$ | Nay, but hear me. / DUKE VINCENTIO: / These eyes, that now are dimm'd like a portly gentleman! |
| $$\tau = 1.0$$ | So prosperous days! / Utter your gravity, / In hand and hope of life and victors wear at the |
| $$\tau = 1.5$$ | There let him sink, and be misery itself forswear this again. / Fetch hither Richard? |
| $$\tau = 1.0$$, top-p 0.8 | Following him a breathing nature's tears: a bride! / Thy father was, and I'll find such a man, |

Each passage looks like Shakespeare locally but is incoherent as a whole; the longest fragments in the generated text that are verbatim identical to the training set are 27–33 characters long, which shows that the 4-gram is largely stitching together pieces of the training set. The effect of temperature is not obvious here, because the conditional distributions of a 4-gram are already very sparse (most contexts have only one or two continuations), and temperature cannot change a distribution that has only one candidate. On a neural language model, the effects of temperature and top-p are much clearer.

## 10. Summary

| Step | What it does | Key formula or number |
|---|---|---|
| Objective | Predict the next token | $$p(x_{1:T}) = \prod_t p(x_t \mid x_{<t})$$; loss = cross-entropy, initially about $$\ln V$$ |
| Tokenization | Byte-level BPE, repeatedly merging the most frequent adjacent pair | GPT-2: 256 + 50000 + 1 = 50257 |
| Structure | Decoder-only Transformer: causal mask, pre-LN, weight tying | $$N \approx 12Ld^2$$; GPT-2 small 124 million |
| Training | Input and target shifted by one, one forward pass computes all positions | $$C \approx 6ND$$ |
| Generation | Autoregressive sampling, temperature + top-p; KV cache for speed | $$p_i \propto \exp(z_i/\tau)$$ |
| Scale | Loss falls as a power law of scale | Compute-optimal is about 20 tokens per parameter |
| Post-training | SFT → RLHF (reward model + PPO) or DPO | Loss only on the answer part; KL constraint |

## 11. Self-check

1. Why can any distribution over sequences be written as a product of "next token" conditional probabilities? What part does the design of the language model decide?
2. How is the training loss of a language model related to the cross-entropy of a classification network? What should the loss of a freshly initialized GPT-2 be?
3. Why use bits per character rather than the per-token loss when comparing models with different tokenizers?
4. Why can a Transformer compute the loss at all positions of a sequence in one forward pass? How do the input and target correspond?
5. What is teacher forcing? What inconsistency between training and generation does it bring?
6. What does each step of BPE training do? Why does the order of merges matter when encoding new text?
7. Why does GPT-2 use byte-level BPE? Why pre-tokenize with a regex first?
8. Give two LLM behavior problems caused by tokenization.
9. What is the difference between pre-LN and post-LN? Why do modern LLMs all use pre-LN?
10. Derive that a block has about $$12d^2$$ parameters, and that the training compute is about $$6ND$$.
11. How do temperature, top-k and top-p each change the sampling distribution? What makes top-p better than top-k?
12. If the parameters double, by roughly how much does the Kaplan scaling law predict the loss will fall? Why is the value of a power law in extrapolation?
13. What is Chinchilla's conclusion? Why do real models often use far more data than "20 tokens per parameter"?
14. How are the SFT and pretraining losses alike and different? What does the KL term in RLHF do? What does DPO leave out?
15. What does each of the two RLHF steps train? Why does the reward model learn only the difference between the scores of two answers? What does PPO add over the plain policy gradient?

<details markdown="1">
<summary>Answers</summary>

1. The chain rule of probability holds for any joint distribution, with no approximation. The model decides only how each conditional probability $$p(x_t \mid x_{<t})$$ is computed from the context.
2. Each position is a $$V$$-class classification whose correct class is the real next token, and the loss is the average of these cross-entropies. At initialization the output is close to a uniform distribution, so the loss is about $$\ln 50257 \approx 10.8$$.
3. Different tokenizers produce tokens of different lengths: the longer the token, the more information each token carries, and the larger the per-token loss naturally is. After normalizing by characters, the measure is "how many bits it takes to compress the same text," which can be compared directly.
4. The causal mask guarantees that position $$t$$ depends only on $$x_{\le t}$$, so the output at every position is a valid "prediction given the context," and none leaks the answer to another. The input is `idx[:, :-1]`, the target is `idx[:, 1:]`, and the output at position $$t$$ predicts $$x_{t+1}$$.
5. During training, the context used to predict each position consists of the real tokens in the training text, not tokens the model generated itself. At generation time the context comes from the model, so if one step goes wrong, what follows faces a context never seen in training, and errors can accumulate (exposure bias).
6. Count all adjacent pairs, merge the most frequent pair into a new token, and record the rule. When encoding, apply the merges in the order they were learned; otherwise the split differs from the one in training, and the same text is encoded as a token sequence the model has never seen.
7. Byte level guarantees that any text can be represented, with no out-of-vocabulary words, and the base vocabulary is only 256. Pre-tokenization keeps merges from crossing the boundaries of words, numbers and punctuation, avoiding redundant tokens such as `dog.` and `dog!`.
8. Counting letters in a word (the model sees subword IDs, not letters); arithmetic (numbers are split into pieces of uneven length); other languages need more tokens; a trailing space in the prompt changes the split.
9. pre-LN puts LayerNorm before the sublayer, so the residual path is a pure identity map; post-LN normalizes after the residual addition. In pre-LN the gradient can flow straight down to the bottom layers along the identity path, so deep networks train more stably and depend less on learning-rate warmup (see [the neural network basics post, Section 7.2](/deep-learning/en/nn-basics/#72-learning-rate-schedules)).
10. Attention has four $$d \times d$$ matrices $$W_Q, W_K, W_V, W_O$$, for $$4d^2$$; the MLP has two matrices, $$d \times 4d$$ and $$4d \times d$$, for $$8d^2$$. In the forward pass each parameter does one multiply-add per token, that is $$2N$$ FLOPs; the backward pass computes one gradient for the activations and one for the weights, about $$4N$$; the total is $$6N$$ per token, multiplied by $$D$$.
11. Temperature scales the logits and controls how sharp the distribution is; top-k keeps only the $$k$$ most likely tokens; top-p keeps the smallest set whose cumulative probability reaches $$p$$. The number of candidates in top-p adapts to the distribution: when it is sharp only a few are kept, and when it is flat more are kept.
12. The loss is multiplied by $$2^{-0.076} \approx 0.95$$, a drop of about 5%. A power law is a straight line on log-log axes; fitting the line with a batch of small models lets us predict the loss of a large model before training it, and so decide how much scale to invest.
13. For a given compute budget, parameters and data should grow in the same proportion, at about 20 tokens per parameter. This minimizes only the training cost; after deployment, inference cost is proportional to the parameter count, so training a smaller model on more data gives a lower total cost.
14. The loss has the same form, the cross-entropy of the next token; SFT uses demonstration data in conversation format and computes the loss only on the answer part. The KL term keeps the policy from drifting too far from the SFT model, preventing it from exploiting loopholes in the reward model and generating degenerate text. DPO leaves out the separate reward model and the reinforcement learning loop of PPO, and trains directly on preference pairs in a supervised way.
15. First train the reward model with preference pairs and the Bradley–Terry loss, then treat the language model as the policy and use PPO to maximize the reward with a KL constraint. People are better at comparing two answers than at giving absolute scores, and absolute scores from different annotators are hard to make consistent; using only the score difference, shifting all rewards by a constant has no effect. The value network serves as a baseline and comes from actor-critic methods; PPO's own contribution is clipping, which limits how much the policy changes in each update.

</details>

## 12. Key takeaways

- A language model just **predicts the next token**: the chain rule splits the sequence probability into a product of conditional probabilities, the training loss is the cross-entropy at each position, and the initial value is about $$\ln V$$.
- **Tokenization**: modern LLMs use byte-level BPE, repeatedly merging the most frequent adjacent pair; GPT-2's vocabulary is 50257, with regex pre-tokenization first. Many "strange" behaviors (counting letters, arithmetic, multilingual cost) come from tokenization.
- **Structure**: decoder-only Transformer, causal mask, pre-LN, MLP width $$4d$$, input and output weights tied; about $$12Ld^2$$ parameters, and GPT-2 small has 124,439,808.
- **Training**: input and target shifted by one, one forward pass computes all positions; training compute is about $$6ND$$.
- **Generation**: autoregressive sampling; temperature controls sharpness, top-p cuts the long tail; the KV cache avoids repeated computation.
- **Scale**: loss falls as a power law in parameters, data and compute; Chinchilla's compute-optimal ratio is about 20 tokens per parameter, and when inference cost is considered, a smaller model is trained on more data.
- **Post-training**: SFT teaches the conversation format, and RLHF (reward model + PPO + KL constraint) or DPO makes answers better match human preferences.
- **n-gram experiment**: with a long context it overfits, because it cannot share statistics between similar contexts, which is exactly the problem neural language models set out to solve.
