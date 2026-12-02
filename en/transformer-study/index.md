---
date: 2026-11-04 21:55:00 -0800
tags: [Transformer]
keywords: >-
  Transformer, attention, self-attention, cross-attention, multi-head attention, positional encoding, mask, label smoothing, seq2seq, RNN.
summary: >-
  Starting from the limits of RNN seq2seq, we motivate attention and then walk through the Transformer module by module: embeddings and positional encoding, scaled dot-product attention, multi-head attention, residuals and LayerNorm, the Encoder, the masked Decoder, cross-attention, the label smoothing loss and token-by-token inference, each with formulas and PyTorch code.
layout: note
lang: en
title: "Transformer: from seq2seq and attention to the full architecture"
description: "Transformer from RNN seq2seq to attention, multi-head attention, encoder-decoder, masks, label smoothing and inference, with formulas and PyTorch code."
---

<style>
.tf-fig{margin:1.2em 0}
.tf-fig svg{width:100%;height:auto;display:block;max-width:720px;margin:0 auto}
.tf-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.tf-fig svg .sm{font-size:11.5px;fill:#667085}
.tf-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# Transformer: from seq2seq and attention to the full architecture

The Transformer is a model proposed in 2017 for machine translation [[1]](#ref-1). Today's LLMs (GPT, LLaMA), vision models (ViT) and the backbones of diffusion models (such as the Transformers in [the DiT post](/deep-learning/en/dit/) and the attention layers in the U-Net of Stable Diffusion) are all built from its basic modules. Its core is the **attention mechanism**: every position in a sequence computes its relevance to all the other positions directly, and then aggregates information weighted by that relevance, so it does not need to pass a state along step by step as an RNN does, and a whole sentence can be computed in parallel.

This post goes in the order "why we need attention → how attention is computed → how the whole Transformer is built → how to train it and run inference". For what each section covers, see [Section 0](#0-roadmap).

## References

This post mainly follows the original Transformer paper [1] and the line-by-line implementation from Harvard NLP [5]; for illustrations it follows [2][4][6], and for an introduction to attention code it follows [3]. Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] Main paper**: Vaswani et al. *Attention Is All You Need*. NeurIPS 2017. [arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762). The model structure, scaled dot-product attention, positional encoding and training setup all follow it.
- <a id="ref-2"></a>**[2] Illustrations of the attention mechanism**: Jay Alammar. [Visualizing A Neural Machine Translation Model (Mechanics of Seq2seq Models With Attention)](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/). Uses animations to explain RNN seq2seq and attention; the animations in [Section 1](#1-background-from-rnn-seq2seq-to-attention) come from here.
- <a id="ref-3"></a>**[3] Writing attention from scratch**: Sebastian Raschka. [Understanding and Coding the Self-Attention Mechanism of Large Language Models From Scratch](https://sebastianraschka.com/blog/2023/self-attention-from-scratch.html). Implements self-attention line by line, a good place to start; it covers only attention, not the complete Transformer.
- <a id="ref-4"></a>**[4] Animations of the whole flow**: Michael Phi. [Illustrated Guide to Transformers – Step by Step Explanation](https://towardsdatascience.com/illustrated-guide-to-transformers-step-by-step-explanation-f74876522bc0) (with an accompanying [video](https://youtu.be/4Bdc55j80l8)). Every step has an animation; there is no code.
- <a id="ref-5"></a>**[5] Line-by-line implementation**: Harvard NLP. [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/). PyTorch code that implements the paper piece by piece (it is not the original authors' code, which is in Google's tensor2tensor); the code in [Section 3](#3-the-transformer-architecture-and-its-flow) is based on it, and it is called the "reference implementation" below.
- <a id="ref-6"></a>**[6] Structure illustrations**: Jay Alammar. [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/). Shows the flow of tensors entirely with figures and no formulas, and is good to read alongside this post.

Suggested reading order: first read [3] and [4] to build intuition, then read this post to follow the formulas and code, and finally implement it yourself with [5] as a guide. To understand further the role of attention in large models, you can watch Andrej Karpathy's lecture at Stanford CS25, [Introduction to Transformers](https://www.youtube.com/watch?v=XfpMkf4rD6E).

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1. Background: from RNN seq2seq to attention | 1.1–1.4 seq2seq, Encoder–Decoder, Embedding, computation of single-layer and multi-layer RNNs; 1.5–1.6 attention on an RNN Decoder: scoring, softmax, weighted sum; 1.7 the core idea and the overall flow of the Transformer | The RNN hidden state must be computed step by step and cannot be parallelized, and the whole input is squeezed into the last hidden state (the context vector); attention lets the Decoder re-weight all the Encoder hidden states at every step; the Transformer drops the RNN, uses only attention, and processes the whole sentence in parallel |
| 2. Notation | The notation of this post, and how it corresponds to the notation of the original paper | The original paper's $$d_{model}$$ and $$d_k$$ are written $$d$$ and $$d_h$$ in this post |
| 3. The Transformer architecture and its flow | 3.1 Overall structure; 3.2 Embedding and positional encoding; 3.3–3.7 Encoder (scaled dot-product attention with a worked example, multi-head attention, residuals and LayerNorm, FFN); 3.8 Decoder (look-ahead mask, cross-attention); 3.9 Assembly; 3.10 Label smoothing loss; 3.11 Inference | Attention turns relevances into weights with softmax, and then takes a weighted average of the values; formulas and reference-implementation code for every module |
| 4–6. Summary, self-check, key takeaways | A summary table in data-flow order, questions and answers, key points and pitfalls | |

### Prerequisites

[Section 1](#1-background-from-rnn-seq2seq-to-attention) starts from seq2seq and RNNs and does not assume you know them; it uses only the neural network basics in the first item below. The other items are needed only for the formulas and code in [Section 3](#3-the-transformer-architecture-and-its-flow).

- **Neural network basics**: the fully connected layer `nn.Linear`, ReLU, softmax (see [the neural network basics post, Section 4.1](/deep-learning/en/nn-basics/#41-logits-and-softmax)), the cross-entropy loss (see [the neural network basics post, Section 4.2](/deep-learning/en/nn-basics/#42-cross-entropy-and-one-hot)), backpropagation (see [the neural network basics post, Section 5](/deep-learning/en/nn-basics/#5-backpropagation-and-autograd)) and optimizers.
- **PyTorch tensor operations**: the batched matrix multiplication of `matmul` (the matrix product acts only on the last two dimensions, and the leading dimensions are treated as batch), reshaping with `view` / `transpose`, and broadcasting. The code in [Section 3](#3-the-transformer-architecture-and-its-flow) uses these operations heavily.
- The [VAE post](/deep-learning/en/generative-models-1-vae/) and [GAN post](/deep-learning/en/generative-models-2-gan/) on this site are not prerequisites for this post, but after reading this post you can go on to [the DiT post](/deep-learning/en/dit/), which replaces the U-Net of diffusion models (see [the neural network basics post, Section 12.2](/deep-learning/en/nn-basics/#122-u-net)) with the Transformer of this post.

## 1. Background: from RNN seq2seq to attention

This section follows [[1]](#ref-1)[[2]](#ref-2).

The Transformer was originally designed for machine translation: the input is an English sentence and the output is a Chinese sentence. To understand why it is designed the way it is, we first need to look at the mainstream approach before it: seq2seq with recurrent neural networks (RNNs), and the attention mechanism that was later added on top of the RNN.

What RNNs and LSTMs have in common is that the computation of every hidden state $$\mathbf{h}_t$$ depends on the previous $$\mathbf{h}_{t-1}$$, so the computation within a sentence **cannot be parallelized**, and training is slow. LSTMs can remember over longer distances through gates, but they still suffer from vanishing gradients (see [the neural network basics post, Section 5.3](/deep-learning/en/nn-basics/#53-vanishing-and-exploding-gradients)), so the context length they can use effectively is limited; and each of their steps does more computation than an RNN, so training is sometimes even slower.

The original Transformer paper [[1]](#ref-1) says the following about recurrent networks:

> Recurrent models typically factor computation along the symbol positions of the input and output sequences. Aligning the positions to steps in computation time, they generate a sequence of hidden states $$h_t$$, as a function of the previous hidden state $$h_{t-1}$$ and the input for position $$t$$.

Below we first review the basic structure of recurrent networks like the RNN (Sections 1.1–1.4), then bring in the attention mechanism (Sections 1.5–1.6), and finally explain how the Transformer does the whole job with attention alone ([Section 1.7](#17-from-attention-to-the-transformer)).

### 1.1 Sequence-to-sequence (seq2seq) models

The content and animations in this subsection come mainly from [[2]](#ref-2).

A sequence-to-sequence (seq2seq) model maps one sequence to another, for example translating an English sentence into a Chinese sentence; the input and output generally have different lengths:

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_1.gif" alt="A seq2seq model maps an input sequence to an output sequence"><figcaption>A seq2seq model: it takes one sequence as input and outputs another. Source: [2]</figcaption></figure>

Take machine translation as an example: the input sequence is a sentence (a sequence of words), and the model reads the words in order, one by one:

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_2.gif" alt="Reading words one by one in machine translation"><figcaption>Machine translation: the model reads the words of the source sentence one by one, and then outputs the translation. Source: [2]</figcaption></figure>

### 1.2 How RNN-style seq2seq models work

A seq2seq model usually consists of an Encoder and a Decoder: the Encoder reads the input sequence and encodes it into a vector called the context vector (or simply the context), which is then handed to the Decoder to decode into the output sequence. The Decoder generates the output tokens one by one, and at each step takes the token generated at the previous step as input ([Section 1.6](#16-the-attention-computation) gives a concrete example).

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_3.gif" alt="The Encoder encodes the input into a context, and the Decoder decodes the output"><figcaption>The Encoder encodes the input into a context, and the Decoder then decodes the output from the context. Source: [2]</figcaption></figure>

Machine translation works the same way:

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_4.gif" alt="Encoder and Decoder in machine translation"><figcaption>The Encoder–Decoder in machine translation. Source: [2]</figcaption></figure>

Before the Transformer appeared, both the Encoder and the Decoder were usually recurrent neural networks (RNNs). "Recurrent" means that the same set of weights is reused at every time step: each time a token is read, this set of weights combines "the current input" and "the hidden state of the previous step" into a new hidden state.

The context vector is **the hidden state of the Encoder at its last time step**, $$\mathbf h_T$$ (for the computation see [Section 1.4.1](#141-the-steps-of-a-single-layer-rnn)). It is a one-dimensional vector whose length equals the dimension $$d$$ of the RNN hidden state, that is, the number of hidden units (also called the hidden size). The figure below illustrates it with a context vector of length 4; in practice it is usually 256, 512 or 1024.

<figure><img src="/deep-learning/assets/transformer-study/context-vector-alammar.png" alt="A context vector of length 4"><figcaption>A context vector of length 4; on the right, the shade of color indicates the size of each value. Source: [2]</figcaption></figure>

Each time the Encoder reads a token it produces a hidden state, so a sentence of length $$T$$ has $$T$$ hidden states, which together form a $$T\times d$$ matrix; seq2seq without attention hands only the last one, $$\mathbf h_T$$, to the Decoder as the context. The attention mechanism in [Section 1.5](#15-the-attention-mechanism) uses all $$T$$ hidden states and re-weights them at every Decoder step, to get the context vector for that step.

### 1.3 Embedding the input words

In machine translation, words must first be mapped to embedding vectors before being fed into the RNN Encoder. Text is first cut into tokens (words or subwords), and each token has an integer id in the vocabulary, so a sentence becomes a sequence of integers, for example `[12, 5, 873, 2]`. The code does this in two steps: first this "token → integer id" vocabulary turns each word into an id, and then `nn.Embedding` turns the id into a vector; this step is the Embedding (see [the neural network basics post, Section 13.1](/deep-learning/en/nn-basics/#131-embedding)). `nn.Embedding(V, d)` is just a learnable $$\lvert\mathcal V\rvert\times d$$ lookup table, where row $$i$$ is the vector of the token with id $$i$$. A sentence of length $$T$$ thus becomes a matrix with $$T$$ rows, one vector per token: an RNN reads it row by row, while the Transformer computes on the whole matrix at once.

The embedding table of the Transformer is trained from scratch together with the model: its initial values are random numbers, and during training it is updated by backpropagation like the other parameters. After training, words with similar usage tend to have similar vectors, but this is a result of training, not something the lookup table brings by itself. Early RNN translation models often initialized this table with separately pretrained word vectors (a few hundred dimensions) such as word2vec or GloVe; the original Transformer paper does not do this.

The figure below illustrates this in a simplified way with embeddings of length 4:

<figure><img src="/deep-learning/assets/transformer-study/word-embedding-alammar.png" alt="Three words each mapped to a vector of length 4"><figcaption>Three French words, each mapped to an embedding vector of length 4 (the values are illustrative). Source: [2]</figcaption></figure>

Below is a piece of code from [[3]](#ref-3) that turns each word of a 6-word sentence into an id and then maps it to a 16-dimensional embedding vector:

```python
import torch
sentence = 'Life is short, eat dessert first'
sentence_split = sentence.replace(',', '').split()
# build a "word → id" vocabulary from the sentence itself
dc = {s: i for i, s in enumerate(sorted(sentence_split))}

sentence_int = torch.tensor([dc[s] for s in sentence_split])
print(sentence_int)                                          # tensor([0, 4, 5, 2, 1, 3])

torch.manual_seed(123)
embed = torch.nn.Embedding(6, 16)                            # vocab size 6, embedding dim 16
embedded_sentence = embed(sentence_int).detach()             # (6, 16)
```

In practice the vocabulary is built in advance (defined by the tokenizer), and is not built on the fly from one sentence.

### 1.4 How an RNN computes

Below we explain the computation using an RNN as the example. An LSTM adds a few gates on top of the RNN, which strengthens its memory of earlier information, but the overall framework is unchanged. First, an animation:

<figure><img src="/deep-learning/assets/transformer-study/RNN_1.gif" alt="An RNN updating its hidden state time step by time step"><figcaption>An RNN reads the input one time step at a time; at each step it computes a new hidden state from the previous hidden state and the current input. Source: [2]</figcaption></figure>

#### 1.4.1 The steps of a single-layer RNN

RNNs come in single-layer and multi-layer forms; let us look at the single-layer one first.

The hidden state of an RNN is a vector of length $$d$$, where $$d$$ is the number of hidden units. Denote the embedding of the input at step $$t$$ by $$\mathbf v_t$$ (of length $$d_e$$), $$t = 1, \dots, T$$, where $$T$$ is the number of words in the sentence. Each time a $$\mathbf v_t$$ is read is called a time step.

Let us first look only at the current input. Each hidden unit $$i$$ has a weight vector $$\mathbf w_i$$ of length $$d_e$$ and a scalar bias $$b_i$$, and it computes a dot product and then adds the bias:

$$
h_{t,i} = \mathbf w_i^\top \mathbf v_t + b_i
$$

$$h_{t,i}$$ is a scalar. With $$d = 256$$ as an example, every time step does 256 such computations, and the 256 results form the hidden state of this step:

$$
\mathbf{h}_t = (h_{t,1}, h_{t,2}, \ldots, h_{t,d})
$$

An actual RNN also uses the hidden state of the previous step and ends with a nonlinear activation (tanh for a standard RNN), so the complete computation is:

$$
h_{t,i}=\tanh\big(\mathbf w_i^\top \mathbf v_t + \mathbf u_i^\top \mathbf h_{t-1} + b_i\big)
$$

Here $$\mathbf u_i$$ is the recurrent weight of the $$i$$-th hidden unit acting on the hidden state of the previous step, of length $$d$$; $$\mathbf h_0$$ is the initial hidden state, usually all zeros. Writing all the hidden units in matrix form gives the familiar $$\mathbf h_t = \tanh(W_{xh}\mathbf v_t + W_{hh}\mathbf h_{t-1} + \mathbf b)$$: row $$i$$ of $$W_{xh}$$ is $$\mathbf w_i^\top$$ and row $$i$$ of $$W_{hh}$$ is $$\mathbf u_i^\top$$.

Every time step uses the same $$W_{xh}$$, $$W_{hh}$$ and $$\mathbf b$$, which do not change with the time step. After repeating $$T$$ times we get the hidden state of the last step, $$\mathbf h_T$$, which is the context vector mentioned in [Section 1.2](#12-how-rnn-style-seq2seq-models-work), of length $$d$$.

The figure below draws the whole computation (with $$d = 8$$ for ease of drawing). The weights in every box are the same set; they are drawn separately only to make each step clear. Compared with the animation above, what each time step does in the animation is one box in this figure.

<figure><img src="/deep-learning/assets/transformer-study/rnn-single-layer.png" alt="The computation of a single-layer RNN"><figcaption>The computation of a single-layer RNN, d = 8. The figure differs from the text in two simplifications: the b<sub>i</sub> multiplied with the previous hidden state should be the recurrent weight u<sub>i</sub> (not a bias), and the bias and the outer tanh are omitted; see the text for the correct expression. Drawn by the author.</figcaption></figure>

The number of parameters of a single-layer RNN is $$d \times d_e$$ (all the $$\mathbf w_i$$) $$+\ d \times d$$ (all the $$\mathbf u_i$$) $$+\ d$$ (all the $$b_i$$). PyTorch's `nn.RNN` gives each of the two parts its own bias, so it is $$d \times d_e + d \times d + 2d$$.

RNN-type modules in PyTorch usually return two results at once:

1. The hidden state of every time step, $$\mathbf{h}_1, \mathbf{h}_2, \ldots, \mathbf{h}_T$$;
2. The hidden state of the last time step, $$\mathbf{h}_T$$, which is the context vector.

#### 1.4.2 Multi-layer RNNs

A multi-layer RNN extends the single-layer one: treat the row above as one layer and stack a few more layers on top of it; the input of each layer at step $$t$$ is the hidden state output by the layer below at step $$t$$.

The figure below is an example of a two-layer RNN, where the superscripts 1 and 2 denote layers 1 and 2. The input of layer 2 is no longer $$\mathbf v_t$$ but the hidden state $$\mathbf h_t^1$$ of layer 1, and the rest of the computation is unchanged. Taking PyTorch's [`nn.LSTM`](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html) as an example, it returns:

1. `output`: the hidden states of the last layer (layer 2 in the figure) at every time step, $$\mathbf{h}_1^2, \mathbf{h}_2^2, \ldots, \mathbf{h}_{T}^2$$, of shape $$(T, B, d)$$ (or $$(B, T, d)$$ when `batch_first=True`);
2. `h_n`: the hidden state of every layer at the last time step (in the figure, $$\mathbf{h}_T^1$$ and $$\mathbf{h}_T^2$$), of shape $$(\text{number of layers}, B, d)$$. The LSTM also returns the cell state `c_n` of the same shape.

<figure><img src="/deep-learning/assets/transformer-study/rnn-two-layer.png" alt="The computation of a two-layer RNN"><figcaption>The computation of a two-layer RNN, where the superscripts denote the layer number. As in the previous figure, the b<sub>i</sub> multiplied with the previous hidden state should be the recurrent weight u<sub>i</sub>, and the bias and tanh are omitted. Drawn by the author.</figcaption></figure>

#### 1.4.3 The limits of RNNs, and where attention comes from

Continuing with machine translation as the example, an RNN works as follows:

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_5.gif" alt="An RNN Encoder updating its hidden state word by word"><figcaption>An RNN Encoder reads words one by one and updates its hidden state; the final hidden state is handed to the Decoder as the context. Source: [2]</figcaption></figure>

The Decoder likewise maintains a hidden state and passes it forward step by step, which is not drawn in the figure above.

The figure below is a complete seq2seq example. The figure draws many copies of the Encoder and Decoder unrolled over time; in reality there is only one of each, and the parameters are shared across time steps. The problem with this structure is that the whole input sentence is compressed into just the last context vector, and the longer the sentence, the more of the earlier information is lost. Even if all the Encoder hidden states are passed to the Decoder (for example, the `output` returned by an LSTM is all the hidden states), if they are just concatenated or averaged, every hidden state has the same weight, and the Decoder cannot focus on the few inputs most relevant to the current output. The attention mechanism was invented to solve this problem.

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_6.gif" alt="An unrolled RNN seq2seq"><figcaption>An RNN seq2seq unrolled over time: after the Encoder has read the whole sentence, the Decoder generates word by word starting from the context. Source: [2]</figcaption></figure>

### 1.5 The attention mechanism

This subsection and Section 1.6 follow [[2]](#ref-2), and all the animations come from [[2]](#ref-2).

Compared with the RNN seq2seq above, a Decoder with attention differs in two ways:

1. **More information is passed in**: the hidden state of every Encoder time step is passed to the Decoder, not just the hidden state of the last step.
2. **One more weighting step**: at each step, the Decoder gives every Encoder hidden state a score, and then takes a weighted sum according to the scores. Hidden states with high scores play a larger role at this step, and those with low scores play a smaller role.

That is, attention selectively puts its "attention" on different inputs. In machine translation, a given output word is often closely related to only a few input words, and attention can match these closely related inputs and outputs.

The figure below shows the first point: all the hidden states of the Encoder are passed to the Decoder.

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_7.gif" alt="All Encoder hidden states are passed to the Decoder"><figcaption>seq2seq with attention: all the hidden states of the Encoder are passed to the Decoder. Source: [2]</figcaption></figure>

Below we take time step 4 as an example to explain what one Decoder step does. Continuing the earlier example, the input has only 3 words, so time steps 1–3 belong to the Encoder and time step 4 is the Decoder's first step. The Decoder first scores each Encoder hidden state, applies softmax to the scores, weights the hidden states with the softmaxed scores, and finally adds them up to get the context vector of this step.

<figure><img src="/deep-learning/assets/transformer-study/attention-step-alammar.png" alt="Attention computation at the 4th time step of the Decoder"><figcaption>The Decoder's attention at time step 4: the 3 Encoder hidden states are scored (13, 9, 9), softmax gives 0.96, 0.02, 0.02, and the weighted sum gives the context vector of this step. Source: [2]</figcaption></figure>

### 1.6 The attention computation

The whole attention flow is as follows:

<figure><img src="/deep-learning/assets/transformer-study/attention_tensor_dance.gif" alt="One time step of an RNN Decoder with attention"><figcaption>One time step of an RNN Decoder with attention: the RNN computes its hidden state, scores it against the Encoder hidden states and weights them to get the context, the two are concatenated and pass through a feed-forward network to output a word. Source: [2]</figcaption></figure>

The Decoder has to score again at every time step. Taking time step 4 (the Decoder's first step) as an example:

1. The Decoder RNN has two inputs at this step: the embedding of the word output at the previous step (the first step has no output yet, so a special token that means "start" is used, which is `<END>` in the animation); and the Decoder RNN's hidden state from the previous step (the first step uses the initial hidden state). The Encoder hidden states do not go into the RNN; they are used only in step 3, for scoring.
2. Do one normal RNN step, and get the Decoder's hidden state for this step, $$\mathbf h^{\text{dec}}_t$$.
3. Compute a score between $$\mathbf h^{\text{dec}}_t$$ and each Encoder hidden state (for example a dot product, or a small learnable network), and then apply softmax to all the scores, so that they are all between 0 and 1 and sum to 1.
4. Take a weighted sum of the Encoder hidden states using the softmaxed scores, to get the context vector of this step.
5. Concatenate the context vector and $$\mathbf h^{\text{dec}}_t$$ into a longer vector, and feed it into a feed-forward network that outputs the word predicted at this step (a distribution over the whole vocabulary). The output of the RNN itself is no longer used.
6. The next time step repeats the process.

Below is an example of this process; the darker the color, the higher the score, and the correspondence between words can be seen:

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_9.gif" alt="The attention distribution at each step of word-by-word translation"><figcaption>The attention distribution at each step of word-by-word translation; the shade of the color indicates the size of the score. Source: [2]</figcaption></figure>

Another, longer English-to-French example, where the alignment is more obvious:

<figure><img src="/deep-learning/assets/transformer-study/attention-alignment-alammar.png" alt="The attention weight matrix for English to French"><figcaption>Attention weights for English-to-French translation: each row is a French output word and each column is an English input word, and the brighter the cell, the larger the weight. Source: [2], the original figure is from Bahdanau et al. 2015.</figcaption></figure>

The attention here still hangs on the RNN: the Decoder's hidden state is still computed step by step. The Transformer goes further and removes the RNN, using **only attention** to model the relations within and between sequences, which is the meaning of the paper title *Attention Is All You Need*.

### 1.7 From attention to the Transformer

To sum up, RNN seq2seq has two problems:

1. **No parallelism**: the hidden state $$\mathbf h_t$$ cannot be computed until $$\mathbf h_{t-1}$$ is done, so a sentence takes as many sequential steps as it has words, and training is slow.
2. **Information has trouble traveling far**: between two words that are far apart, information has to pass through many hidden states; without attention, the whole source sentence is also squeezed into one fixed-length context vector, and the longer the sentence, the more is lost.

The attention of Sections 1.5–1.6 solves half of the second problem: at every step, the Decoder can take information directly from any Encoder hidden state. But the Encoder and the Decoder themselves are still RNNs, so the first problem remains.

The idea of the Transformer is this: if attention lets the Decoder take information directly from any position of the source sentence, then the words **within** one sentence can also exchange information directly through attention, with no RNN passing it along step by step. This is self-attention: every token in the sentence acts as a query, computes its relevance to all the tokens of the same sentence, normalizes the relevances with softmax into weights, and takes a weighted average of all the token vectors as its own new vector. The computation is the same as steps 3 and 4 in Section 1.6, except that both sides of the scoring are now words of the same sentence. In the figure below, the 3rd token, "it", acts as the query, its relevance to each of the 4 positions is computed, the resulting weights sum to 1, and the output is the weighted sum of the 4 vectors:

<figure class="tf-fig">
<svg viewBox="0 0 720 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Diagram of the attention mechanism">
  <defs><marker id="tfa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#667085"/></marker></defs>
  <text x="20" y="40">Inputs</text>
  <g>
    <rect x="110" y="18" width="110" height="36" rx="8" fill="#e8f0fe" stroke="#4c6ef5"/><text x="165" y="41" text-anchor="middle">x₁ kitten</text>
    <rect x="240" y="18" width="110" height="36" rx="8" fill="#e8f0fe" stroke="#4c6ef5"/><text x="295" y="41" text-anchor="middle">x₂ sat</text>
    <rect x="370" y="18" width="110" height="36" rx="8" fill="#fff4e5" stroke="#f08c00" stroke-width="2"/><text x="425" y="41" text-anchor="middle">x₃ it (query)</text>
    <rect x="500" y="18" width="110" height="36" rx="8" fill="#e8f0fe" stroke="#4c6ef5"/><text x="555" y="41" text-anchor="middle">x₄ purred</text>
  </g>
  <text x="20" y="110">Relevance</text>
  <text x="20" y="128" class="sm">after softmax</text>
  <g fill="#4c6ef5" opacity="0.85">
    <rect x="145" y="78" width="40" height="54"/>
    <rect x="275" y="120" width="40" height="12"/>
    <rect x="405" y="102" width="40" height="30"/>
    <rect x="535" y="126" width="40" height="6"/>
  </g>
  <text x="165" y="150" text-anchor="middle" class="sm">0.60</text>
  <text x="295" y="150" text-anchor="middle" class="sm">0.12</text>
  <text x="425" y="150" text-anchor="middle" class="sm">0.23</text>
  <text x="555" y="150" text-anchor="middle" class="sm">0.05</text>
  <g stroke="#667085" fill="none" marker-end="url(#tfa)">
    <path d="M165,158 C165,190 330,190 355,205"/>
    <path d="M295,158 C295,185 340,195 360,203"/>
    <path d="M425,158 C425,185 390,195 375,203"/>
    <path d="M555,158 C555,190 420,192 385,205"/>
  </g>
  <rect x="190" y="206" width="340" height="34" rx="8" fill="#ebfbee" stroke="#2f9e44"/>
  <text x="360" y="228" text-anchor="middle">Output = 0.60·x₁ + 0.12·x₂ + 0.23·x₃ + 0.05·x₄</text>
</svg>
<figcaption>The intuition behind attention: the pronoun "it" is most related to "kitten", so "kitten" contributes the largest share of the output vector. The weights are illustrative values.</figcaption>
</figure>

This has two immediate benefits. First, the computation for each token depends only on all the vectors of the previous layer, not on the results of other tokens in the same layer, so the whole sentence can be written as a few matrix multiplications and computed at once, and training is fully parallel. Second, any two positions are only one step apart, so distance is no longer an obstacle. [[4]](#ref-4) sums this up as attention having an "infinite reference window": an RNN can effectively use the shortest context, LSTMs and GRUs somewhat longer, while attention can in theory use context of any length, and all the relevant history can be used directly; the price is that the amount of computation grows quadratically with the sequence length, because a score has to be computed for every pair of tokens.

Removing the RNN means two things have to be added back. Self-attention by itself does not know the order of the words, so a positional encoding that represents position is added to the input ([Section 3.2.2](#322-positional-encoding)). When the Decoder generates word $$t$$ it must not see the words after it, so a mask blocks the future positions ([Section 3.8.2](#382-the-first-multi-head-attention-masked-self-attention)).

Taking English-to-Chinese translation as the example, the Transformer works roughly as follows (the full structure diagram, and an interactive diagram where each module can be opened, are in [Section 3.1](#31-the-transformer-flow-chart)):

1. **Input**: the source sentence is cut into tokens and turned into ids; each id is looked up in the embedding table and a positional encoding is added, giving one vector per token.
2. **Encoder**: a stack of identical layers. Each layer first does self-attention (every source token looks at all source tokens), then passes each token separately through a small feed-forward network. The output is one vector per source token that "has seen the context of the whole sentence".
3. **Decoder**: also a stack of identical layers. Each layer first does masked self-attention (every target token looks only at itself and the tokens already generated before it), then cross-attention: the vectors on the Decoder side act as queries, scoring and weighting the Encoder outputs, which plays the same role as the attention on the RNN in Sections 1.5–1.6; last comes a feed-forward network.
4. **Output**: a Linear layer plus softmax gives the probability of the next word over the whole vocabulary. During training the whole target sentence is fed in at once and all positions are computed in parallel; at inference time words can only be generated one at a time.

After this section you should know: the Transformer addresses two problems of RNNs, namely that they must compute step by step and that information has trouble traveling far; its core idea is to replace recurrence with attention, so that every position takes a weighted sum over all positions directly; overall it is still an Encoder–Decoder. [Section 2](#2-notation) fixes the notation for the rest of the post, and [Section 3](#3-the-transformer-architecture-and-its-flow) follows the flow above and gives the formulas and code module by module: Section 3.2 covers the embedding and positional encoding, Sections 3.3–3.7 the Encoder (Section 3.4 spells out exactly how attention is computed and works an example by hand), Section 3.8 the Decoder, Section 3.9 puts them together, and Sections 3.10 and 3.11 cover the training loss and inference.

## 2. Notation

This post is about the original Transformer. The original paper writes the model width as $$d_{model}$$ and the dimension of each head as $$d_k$$ ($$=d_v$$); this post follows the notation used across the site and writes $$d$$ and $$d_h = d/h$$. The code keeps the variable names of the reference implementation [[5]](#ref-5), so the code still uses `d_model` and `d_k`.

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$B$$ | Batch size, for example 32 | `batch_size` | Scalar |
| $$T$$ | Sequence length: the number of tokens of the longest sentence in the current batch (shorter ones are padded); in cross-attention, the length on the query side (the target sentence) | `seq_len`, `tgt_len` | Scalar |
| $$S$$ | The length on the key and value side (the source sentence) in cross-attention | `src_len` | Scalar |
| $$d$$ | Model width: the embedding dimension, also the input and output dimension of every layer, that is, the original paper's $$d_{model}$$, for example 512 | `d_model` | Scalar |
| $$h$$ | Number of attention heads, for example 8 | `h` | Scalar |
| $$d_h$$ | Dimension of each head, $$d/h$$, that is, the original paper's $$d_k = d_v$$, for example 64 | `d_k` | Scalar |
| $$d_{ff}$$ | Dimension of the middle layer of the feed-forward network, for example 2048 | `d_ff` | Scalar |
| $$L$$ | Number of Encoder / Decoder layers, for example 6 (the "N×" in Figure 1 of the original paper) | `N` | Scalar |
| $$\lvert\mathcal V\rvert$$ | Vocabulary size (written $$V$$ across the site; in this post it is written $$\lvert\mathcal V\rvert$$ to distinguish it from the value matrix $$V$$) | `vocab`, `src_vocab`, `tgt_vocab` | Scalar |
| $$X$$ | Input of a layer: the result of embedding plus positional encoding, or the output of the previous layer | `x` | $$(B, T, d)$$ |
| $$Q, K, V$$ | Query, key and value matrices | `query`, `key`, `value` | Single head $$(B, T, d_h)$$, multi-head $$(B, h, T, d_h)$$; in cross-attention the length of $$K$$ and $$V$$ is $$S$$ |
| $$A$$ | Attention weights (after softmax) | `p_attn`, `self.attn` | $$(B, h, T, S)$$ |
| $$M$$ | Mask: allowed positions are 0 and masked positions are $$-\infty$$; in the code it is a 0/1 tensor where 0 means masked | `src_mask`, `tgt_mask` | $$(B, 1, S)$$ or $$(B, T, T)$$ |
| $$PE$$ | Positional encoding | `pe` | $$(1, \mathrm{max\_len}, d)$$ |
| $$\epsilon_{ls}$$ | Label smoothing coefficient, for example 0.1 | `smoothing` | Scalar |

The notation in the table above is used from [Section 3](#3-the-transformer-architecture-and-its-flow) on. When [Section 1](#1-background-from-rnn-seq2seq-to-attention) reviews RNNs, $$d$$ denotes the dimension of the hidden state (the number of hidden units), $$d_e$$ denotes the dimension of the input embedding, and $$T$$ is the number of words in the sentence; the hidden state at step $$t$$ follows the convention and is written in boldface $$\mathbf h_t$$, which has nothing to do with the number of heads $$h$$. In the figures cited from [3], $$n$$ and $$m$$ denote token counts, corresponding to $$T$$ and $$S$$ in this post.

## 3. The Transformer architecture and its flow

This section follows [[4]](#ref-4)[[5]](#ref-5), and the code is based on [[5]](#ref-5).

### 3.1 The Transformer flow chart

The overall structure of the Transformer is as follows, with the Encoder on the left and the Decoder on the right:

<figure><img src="/deep-learning/assets/transformer-study/transformer-architecture.png" alt="The overall structure of the Transformer"><figcaption>The overall structure of the Transformer. The gray box on the left is one Encoder layer and the gray box on the right is one Decoder layer; "N×" means repeated N times (written L in this post). Source: Figure 1 of Vaswani et al. 2017 [1]</figcaption></figure>

The whole framework can be divided into a few major modules:

- Data preprocessing: the input embedding and positional encoding, that is, the Input / Output Embedding and Positional Encoding at the very bottom of the figure.
- Encoder: encodes the input sentence; its core is multi-head attention (Multi-Head Attention).
- Decoder: decodes by combining the output of the Encoder with the output generated so far; its core is also multi-head attention.
- The Linear and Softmax at the very top: turn the output of the Decoder into a probability distribution over the vocabulary; the reference implementation calls them the Generator ([Section 3.9](#39-the-complete-transformer-implementation)).

The core module among them is multi-head attention. It is used in two ways in the Transformer: when Q, K and V come from the same sequence it is called **Self-Attention** (the attention in the Encoder, and the first attention in the Decoder); when Q comes from the Decoder and K and V come from the Encoder output it is called **Cross-Attention** (the second attention in the Decoder, see [Section 3.8.3](#383-cross-attention)).

The interactive figure below takes the structure diagram above apart: click any module to see its input and output shapes, its formula, the code in the reference implementation and the corresponding section, and modules marked with + can be expanded to show their insides; you can also click "Next" to walk through one forward pass in the order the data flows. While reading the later sections you can come back to it at any time for reference.

<figure class="viz-figure">
<div class="viz" data-viz="transformer"><p class="viz-fallback">This is an interactive Transformer structure browser, and it needs JavaScript to be displayed. See the figure above for the overall structure, and the summary table in Section 4 for the shapes of each module.</p></div>
<figcaption>The Transformer structure browser (an English-to-Chinese example, B = 1, S = 7, T = 6): click a module to see its input and output shapes, formula and code, and expand the modules marked with +; "Next" walks through one forward pass in order; in the upper right you can change d and h, or replace the shapes with concrete numbers. The shading in the attention grid is illustrative values.</figcaption>
</figure>

### 3.2 Data preprocessing

Data preprocessing consists of two parts: the input embedding and the positional encoding.

#### 3.2.1 Input embedding

This is the same as [Section 1.3](#13-embedding-the-input-words): each token id is mapped to a $$d$$-dimensional vector through a learnable lookup table, and Section 1.3 gives a small example with 6 words. In practice, a predefined vocabulary (tokenizer) first cuts the text into tokens and converts them to ids, and then the embedding is applied.

**Reference implementation**

The code below is from [[5]](#ref-5).

```python
class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        self.lut = nn.Embedding(vocab, d_model)   # lookup table, (|V|, d)
        self.d_model = d_model

    def forward(self, x):
        # x: token ids (B, T) -> (B, T, d)
        return self.lut(x) * math.sqrt(self.d_model)
```

After the lookup, the output is also multiplied by $$\sqrt d$$. Section 3.4 of the original paper only says "in the embedding layers, we multiply those weights by $$\sqrt{d_{model}}$$" and gives no reason. A common explanation is that the initial values of the embedding are small (the reference implementation uses Xavier initialization, and with a large vocabulary every element is far smaller than 1); after multiplying by $$\sqrt d$$, its magnitude is comparable to that of the positional encoding, whose values lie in $$[-1, 1]$$, so that the information of the word is not drowned out by the positional encoding when the two are added.

#### 3.2.2 Positional encoding

- Other reference: [A Gentle Introduction to Positional Encoding in Transformer Models, Part 1 - MachineLearningMastery](https://machinelearningmastery.com/a-gentle-introduction-to-positional-encoding-in-transformer-models-part-1/).

The positional encoding comes after the Input Embedding, that is, the Positional Encoding in the structure diagram and the plus sign next to it. The Transformer has no structure like an RNN that feeds tokens in one time step at a time, and self-attention without positional encoding is permutation-equivariant: if you shuffle the order of the input tokens, the output of each token does not change, it just moves with the token to its new position. So the model cannot tell word order, and position information must be added to the embedding of each position. In the words of the original paper:

> Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence.

The original paper constructs the positional encoding with sin / cos functions:

$$
PE_{(pos,\,2i)}=\sin\!\Big(\frac{pos}{10000^{2i/d}}\Big),\qquad
PE_{(pos,\,2i+1)}=\cos\!\Big(\frac{pos}{10000^{2i/d}}\Big)
$$

Here $$pos$$ is the position of the token in the sentence, taking the values $$0, 1, \dots, T-1$$; $$2i$$ and $$2i+1$$ are indices along the embedding dimension, $$i = 0, 1, \dots, d/2-1$$. Even dimensions use sin and odd dimensions use cos, the same pair $$(2i, 2i+1)$$ shares one frequency, and the larger $$i$$ is, the lower the frequency.

The encoding of each position is also a vector of length $$d$$, so it can be added directly to the embedding: $$X = X + PE$$, and the result is the input of the first Encoder layer. The positional encoding depends only on the position, not on the input $$X$$, and contains no trainable parameters.

**Reference implementation**

The code below is from the Positional Encoding section of [[5]](#ref-5).

```python
class PositionalEncoding(nn.Module):
    "Implement the PE function."

    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # precompute the encodings of the first max_len positions
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)            # (max_len, 1)
        # compute frequencies only for even indices 2i:
        # exp(-2i·ln(10000)/d) = 1/10000^(2i/d)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )                                                            # (d/2,)
        pe[:, 0::2] = torch.sin(position * div_term)                 # sin on even dimensions
        pe[:, 1::2] = torch.cos(position * div_term)                 # cos on odd dimensions
        pe = pe.unsqueeze(0)                  # (1, max_len, d), so it can be added to a batch
        self.register_buffer("pe", pe)        # a buffer is not a parameter and is not trained

    def forward(self, x):
        # x: (B, T, d), requires T <= max_len
        # requires_grad_(False) is redundant: pe is a buffer and needs no gradient anyway
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)
```

A few notes:

- The code uses exp and log to compute the $$1/10000^{2i/d}$$ in the formula: first compute $$-2i\ln 10000/d$$, then take exp.
- The $$2i$$ and $$2i+1$$ in the formula are only there to distinguish even from odd dimensions. `torch.arange(0, d_model, 2)` gives all the even indices $$2i$$ directly, so `div_term` is computed only once, and then filled into the even and odd columns of `pe` with sin and cos respectively.
- `pe` is registered with `register_buffer`: it moves with `model.to(device)` and is saved in the `state_dict`, but it is not in `model.parameters()`, so the optimizer does not update it. The `requires_grad_(False)` in `forward` is therefore redundant, and removing it does not change the result.

### 3.3 The structure of the Encoder

The Encoder is a stack of $$L$$ layers with identical structure ($$L = 6$$ in the original paper), and each layer is called an EncoderLayer. It corresponds to the part inside the gray box on the left of the structure diagram in [Section 3.1](#31-the-transformer-flow-chart): one multi-head attention and one feed-forward network (Feed Forward), each followed by an Add & Norm. The figure below is an expanded EncoderLayer: its input is the embedding with positional encoding added, and its output is a sequence of vectors of the same shape, which is sent to the next layer. The next few subsections introduce the modules in it one by one.

<figure><img src="/deep-learning/assets/transformer-study/encoder-layer-phi.png" alt="The structure of an Encoder layer"><figcaption>One Encoder layer: multi-head attention → Add & Norm → feed-forward network → Add & Norm; the input and output are both one vector per token. Source: [4]</figcaption></figure>

### 3.4 Scaled dot-product attention (single head)

Multi-head attention consists of $$h$$ parallel heads, and every head does the same kind of computation: scaled dot-product attention. This section looks at a single head.

Two sets of concepts need to be told apart here. Single-head and multi-head are about how many sets of attention are computed in parallel; self-attention and cross-attention are about where Q, K and V come from: when all three come from the same sequence it is self-attention, and when Q comes from one sequence and K and V from another it is cross-attention ([Section 3.8.3](#383-cross-attention)). The two sets of concepts are independent of each other: the attention in the Encoder is multi-head self-attention, and the middle attention in the Decoder is multi-head cross-attention. Below we take the self-attention of the Encoder as the example.

The flow of attention is shown in the figure below. The input X (the embedding with positional encoding added) is split into three paths, which give Q, K and V respectively:

<figure><img src="/deep-learning/assets/transformer-study/attention-flow-phi.png" alt="The computation flow of attention"><figcaption>The computation flow of attention: Q, K and V each pass through a Linear layer, Q is multiplied with K, scaled and passed through softmax, and then multiplied with V. The Concat and Linear at the top exist only in multi-head attention and are absent for a single head. Source: [4]</figcaption></figure>

The figure below marks the shape at every step:

<figure><img src="/deep-learning/assets/transformer-study/self-attention-shapes-raschka.png" alt="The shapes at each step of single-head self-attention"><figcaption>The shapes at each step of single-head self-attention. The n in the figure is the number of tokens, corresponding to T in this post; d is the embedding dimension; d<sub>q</sub> = d<sub>k</sub> and d<sub>v</sub> are the dimensions after projection, corresponding to d<sub>h</sub> in this post in the multi-head case; the output is written Z. Source: [3]</figcaption></figure>

The input X of attention has shape $$T\times d$$ (omitting the batch dimension): $$T$$ is the number of tokens (often written `seq_len` in code, taken as the length of the longest sentence in the current batch), and $$d$$ is the embedding dimension, for example 512. The steps are explained one by one below.

#### 1) Compute Q, K and V with Linear layers

X passes through three Linear layers (the query, key and value layers) to give the three matrices Q, K and V:

$$
Q = XW^Q,\qquad K = XW^K,\qquad V = XW^V
$$

Q and K are going to be dot-multiplied, so their dimensions must be equal ($$d_q = d_k$$); the dimension $$d_v$$ of V may differ. In actual implementations the three are usually equal, and a common value in multi-head attention is 64 dimensions per head. In self-attention Q, K and V all come from the same X and the number of tokens is $$T$$ for all of them; in cross-attention K and V come from another sequence, and their number of tokens can differ from that of Q.

#### 2) Multiply Q and K to get the scores

$$
\text{Scores}=QK^\top
$$

Scores is a $$T\times T$$ square matrix; the entry in row $$i$$, column $$j$$ is the dot product of the query of token $$i$$ and the key of token $$j$$, and it says how much token $$i$$ should attend to token $$j$$. Row $$i$$ is the scores of token $$i$$ against all tokens. The figure below is an example with 4 tokens and 3 dimensions per head, and the right side is an illustration of a scores matrix.

<figure><img src="/deep-learning/assets/transformer-study/qk-scores-phi.png" alt="Multiplying query and key to get the scores"><figcaption>Left: multiplying query and key gives the 4×4 scores; right: illustrative values of the scores, where each row is the scores of one token against all tokens. The shapes of query and key in the figure are drawn the wrong way round: Q should be 4×3 (4 tokens, 3 dimensions each), and what it is multiplied with is the 3×4 K<sup>⊤</sup>. Source: [4]</figcaption></figure>

#### 3) Scaling

Divide the scores by $$\sqrt{d_h}$$:

$$
\text{Scores}=\frac{QK^\top}{\sqrt{d_h}}
$$

The reason is: if every dimension of q and k is an independent variable with mean 0 and variance 1, the variance of their dot product is $$d_h$$, and the larger $$d_h$$ is, the larger the dot product. When the values are very large, softmax becomes very "peaked" and almost turns into one-hot, and then the gradient of softmax is very small and training becomes very difficult. Dividing by $$\sqrt{d_h}$$ pulls the variance back to exactly 1 (the explanation in Section 3.2.1 of the original paper).

#### 4) Mask out invalid positions with a mask (optional, but very common)

The sentences in a batch usually have different lengths, but a batch must be a tensor of fixed shape $$(B, T)$$, and $$T$$ is usually the length of the longest sentence in the current batch (sometimes the maximum length in the whole dataset). Shorter sentences are padded at the end with a dedicated pad token, whose id is usually 0. A pad does not correspond to any real word, so when computing attention no token should attend to the positions of the pads; these positions in the scores must therefore be masked out, so that their weight after softmax is 0. Words that are not in the vocabulary are different: they are mapped to a dedicated `<unk>` token, and `<unk>` is a normal token, which takes part in the computation and is not masked.

<figure><img src="/deep-learning/assets/transformer-study/padding-mask.png" alt="Illustration of the pad mask"><figcaption>Left: the token matrix of a batch, where white is pad; middle: for one sentence, the positions in the scores that involve pads (yellow) are masked, and softmax runs along each row; right: the scaled dot-product attention of Figure 2 of the original paper, where Mask comes after Scale and before SoftMax. The reference implementation masks only the columns where the pads are (pad as key), and the row of the pad itself is computed as usual and is later ignored in the loss. Source: the original source could not be confirmed; the right sub-figure is from the original paper [1].</figcaption></figure>

The implementation is straightforward: build a 0/1 mask from the token ids, with 0 at pad positions and 1 elsewhere. Let `src` be the token id tensor of shape $$(B, T)$$ (the pads have already been added at the ends of the sentences when the batch was built); then `src_mask = (src != pad)`, where `pad = 0`. To act on the scores it also has to be turned into $$(B, 1, T)$$ with `unsqueeze(-2)`.

The shape of the scores is $$(B, T, T)$$, and they are masked with `scores = scores.masked_fill(src_mask == 0, -1e9)`. `masked_fill` supports broadcasting: the $$(B, 1, T)$$ mask is first expanded to $$(B, T, T)$$, that is, every row masks the same columns, and then the positions where the mask is 0 are set to -1e9 (which acts like $$-\infty$$). They are not set to 0 because softmax comes next: $$\text{softmax}(x)_i = e^{x_i}/\sum_j e^{x_j}$$, and when a score is 0, $$e^0=1$$ and the position still gets weight; only when the score goes to $$-\infty$$ does $$e^{x}\to 0$$. The code uses -1e9 rather than a real `-inf` to avoid NaN from softmax when a whole row is masked.

The Encoder and the Decoder use different masks. The input of the Encoder is the complete source sentence, and every word can see all the words before and after it in the sentence, so the mask only needs to mask the pads. The Decoder predicts words one by one and must not use later words when predicting the current one (during training the whole sentence is fed in together, and the later words still have to be blocked with a mask), so it must also mask future positions, see [Section 3.8.2](#382-the-first-multi-head-attention-masked-self-attention).

#### 5) Softmax

Apply softmax to each row of the scores to turn the scores into weights: each value is between 0 and 1, the sum of a row is 1, and the relative order is unchanged; the exponential also widens the gaps, so positions with large scores get weights closer to 1 and those with small scores get weights closer to 0, which concentrates attention on the high-scoring positions. What we get is the attention weight matrix:

$$
A=\text{softmax}(\text{Scores})
$$

Softmax runs over the last dimension (`dim=-1`), that is, each query (each row) is normalized over all the keys. The [worked example](#working-it-out-by-hand) later in this section gives a concrete $$A$$.

#### 6) Multiply with V

The output of attention is the product of the weight matrix and V:

$$
\text{Output}=AV
$$

Note the order: $$A$$ comes first and $$V$$ second: $$A$$ is $$T \times T$$, $$V$$ is $$T \times d_v$$, and the product is $$T \times d_v$$. Row $$i$$ of the output is the weighted average of the rows of $$V$$ with the weights in row $$i$$ of $$A$$, and the worked example later in this section demonstrates this step.

The names Query, Key and Value can be understood by analogy with a retrieval system (from [an answer on Cross Validated](https://stats.stackexchange.com/questions/421935/what-exactly-are-keys-queries-and-values-inattention-mechanisms)): when you search on a video site, the search engine matches the query (the text you type in the search box) against the key of every video in the database (title, description and so on), and then presents the best-matching videos (the values). In terms of attention: the dot product of the query with each key is the matching score of that item, and the output is the result of weighting all the values by their matching scores. The difference is that a retrieval system returns only the few best matches, while attention returns a "soft" weighted average of all the values.

#### Summary of the flow

The flow of single-head attention in formulas:

$$
\begin{aligned}
Q,K,V &= XW^Q,\ XW^K,\ XW^V\\
\text{Scores} &= QK^\top / \sqrt{d_h}\\
\text{Scores} &= \text{Mask}(\text{Scores})\\
A &= \text{softmax}(\text{Scores})\\
\text{Output} &= AV
\end{aligned}
$$

#### Working it out by hand

Take 3 tokens, each a 2-dimensional vector, and for simplicity let $$Q=K=V=X$$:

$$
X=\begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix},\qquad
\frac{QK^\top}{\sqrt{2}}=\frac{1}{\sqrt 2}\begin{pmatrix}1&0&1\\0&1&1\\1&1&2\end{pmatrix}
$$

Applying softmax to each row gives the attention weights $$A$$, and multiplying by $$V$$ gives the output:

| token | Weights (over x₁, x₂, x₃) | Output $$AV$$ |
|---|---|---|
| x₁ = (1, 0) | 0.401, 0.198, 0.401 | (0.802, 0.599) |
| x₂ = (0, 1) | 0.198, 0.401, 0.401 | (0.599, 0.802) |
| x₃ = (1, 1) | 0.248, 0.248, 0.503 | (0.752, 0.752) |

We can see that each row of weights sums to 1; the dot products of x₁ with itself and with x₃ are both 1, and with x₂ it is 0, so its output is made mainly of x₁ and x₃. Every row of the output is a weighted average of the rows of $$V$$, and the shape is the same as the input.

#### Reference implementation

The code below is from [[5]](#ref-5), with comments added by this post. Since PyTorch 2.0 there is also a built-in `F.scaled_dot_product_attention` with the same function (the example below compares against it). Here we show only the attention function itself: its inputs are already Q, K and V, and the three Linear layers are applied before the call, so that self-attention and cross-attention can share this one function, differing only in the Q, K and V passed in.

```python
def attention(query, key, value, mask=None, dropout=None):
    "Compute 'Scaled Dot Product Attention'"
    # single head: query (B, T, d_h), key / value (B, S, d_h)
    # multi-head: query (B, h, T, d_h), key / value (B, h, S, d_h)
    # self-attention: S = T; cross-attention: query comes from the Decoder (length T),
    #   key / value come from the Encoder (length S)
    # mask: the Encoder self-attention and cross-attention use src_mask (B, 1, S),
    #   the Decoder self-attention uses tgt_mask (B, T, T);
    #   for multi-head, the head dimension has already been added outside
    d_k = query.size(-1)
    # matmul works on the last two dims only; B and h are treated as batch:
    # (..., T, d_h) @ (..., d_h, S) -> (..., T, S)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        # fill masked positions with a very large negative number, so the weight is
        # about 0 after softmax; masked_fill supports broadcasting
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = scores.softmax(dim=-1)                 # normalize over the last (key) dimension
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn      # (..., T, d_h), (..., T, S)
```

Below, this function reproduces the worked example above, then adds the causal mask used by the Decoder (each position can see only itself and the positions before it, see [Section 3.8.2](#382-the-first-multi-head-attention-masked-self-attention)), and compares with PyTorch's built-in `F.scaled_dot_product_attention`:

```python
import math, torch
import torch.nn.functional as F
# attention() is the function above

# 1) The worked example: 3 tokens, d = 2, Q = K = V = X
X = torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]])
out, a = attention(X, X, X)
print(a.round(decimals=3)); print(out.round(decimals=3))

# 2) Self-attention with a causal mask, compared with the PyTorch built-in
torch.manual_seed(0)
B, T, d = 2, 5, 8
x = torch.randn(B, T, d)
Wq, Wk, Wv = (torch.nn.Linear(d, d, bias=False) for _ in range(3))
q, k, v = Wq(x), Wk(x), Wv(x)
causal = torch.tril(torch.ones(T, T)).unsqueeze(0)              # (1, T, T), lower triangle = 1
y, a = attention(q, k, v, causal)
y_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(y.shape, torch.allclose(y, y_ref, atol=1e-6))             # torch.Size([2, 5, 8]) True
print(a[0].round(decimals=2))                                   # the upper triangle is all 0
```

### 3.5 Multi-head attention

Multi-head attention (Multi-Head Attention) is just scaled dot-product attention copied $$h$$ times and computed in parallel. The heads are independent of each other, and every head has its own query, key and value projections (this is different from multi-layer RNNs, whose layers are connected in series). The motivation is to let each head learn a different kind of association.

On the left of the figure below is the flow of multi-head attention, and on the right is an illustration with two heads: each head computes attention on its own, and when they are done the results of all heads are concatenated (Concat) and then pass through a Linear layer (the red box in the left figure). Single-head attention does not need this step.

<figure><img src="/deep-learning/assets/transformer-study/multi-head-phi.png" alt="Illustration of multi-head attention"><figcaption>Left: the flow of multi-head attention, where the Concat and Linear in the red box are specific to multi-head; right: two heads each compute self-attention with their own query, key and value, and the N = 2 in the figure is the number of heads, written h in this post. Source: [4]</figcaption></figure>

In formulas:

$$
\text{MultiHead}(Q,K,V)=\text{Concat}(\text{head}_1,\ldots,\text{head}_h)\,W^O,\qquad
\text{head}_i=\text{Attention}(QW_i^Q,\,KW_i^K,\,VW_i^V)
$$

Here $$W_i^Q, W_i^K, W_i^V$$ are all $$d\times d_h$$, and $$W^O$$ is $$d\times d$$. The implementation places the $$h$$ matrices $$W_i^Q$$ side by side into one $$d\times d$$ matrix and uses one `nn.Linear(d, d)` to compute the queries of all heads at once, and likewise for K and V, so the four projections are all $$d\times d$$, for $$4d^2$$ weights in total (not counting biases).

#### Reference implementation

The code below is from [[5]](#ref-5); the multi-head attention calls the attention function above internally.

With multiple heads, the shapes of Q, K and V change from $$(B, T, d)$$ to $$(B, h, T, d_h)$$: first split the last dimension $$d$$ into the two dimensions $$h$$ and $$d_h$$, and then swap dimensions 1 and 2, that is, $$(B, T, d) \to (B, T, h, d_h) \to (B, h, T, d_h)$$. The attention function computes only over the last two dimensions, and the extra $$h$$ dimension is treated as batch, like $$B$$, so the function needs no change. For example, with $$d = 512$$ and $$h = 8$$, $$d_h = 64$$, which is the dimension of each head in Section 4.4.

```python
def clones(module, N):
    "Deep-copy the module N times and put the copies in a ModuleList"
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        # h: number of heads, e.g. 8; d_model: model width d, e.g. 512
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        self.d_k = d_model // h   # dimension d_h of each head, e.g. 64; assumes d_v = d_k
        self.h = h
        # 4 Linear layers of d×d: the first 3 are the projections of Q, K, V
        # (all heads together), the last one is the output projection W^O
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        # query: (B, T, d), key / value: (B, S, d); in self-attention they are the same tensor
        # mask: (B, 1, S) or (B, T, T)
        if mask is not None:
            # add a head dimension so the same mask applies to all heads:
            # (B, 1, S) -> (B, 1, 1, S), (B, T, T) -> (B, 1, T, T)
            mask = mask.unsqueeze(1)
        batch_size = query.size(0)

        # project, then split into heads: (B, T, d) -> (B, T, h, d_h) -> (B, h, T, d_h)
        # zip truncates to the shorter side, so only the first 3 Linear layers are used here
        query, key, value = [
            lin(x).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]

        # x: (B, h, T, d_h), self.attn: (B, h, T, S)
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

        # concatenate all heads: (B, h, T, d_h) -> (B, T, h, d_h) -> (B, T, d)
        # transpose only changes the access order, not the memory layout; view needs
        # contiguous memory, so contiguous() is called in between
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)
        del query, key, value
        return self.linears[-1](x)   # output projection W^O, (B, T, d)
```

### 3.6 Operations after attention in the Encoder

After multi-head attention there are a few more operations: two Add & Norm steps with a feed-forward network (Feed Forward) between them, corresponding to the part above the multi-head attention in the gray box on the left of the structure diagram in [Section 3.1](#31-the-transformer-flow-chart). They are explained one by one below.

#### 1) Residual connection

Add the input X of the multi-head attention directly to its output. The final Linear of the multi-head attention guarantees that the output has the same shape as X, both $$(B, T, d)$$:

$$
X = X + \text{MultiHead}(X)
$$

#### 2) LayerNorm

Apply LayerNorm (see [the neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-four-kinds-of-normalization)) to the result of the residual (see [the neural network basics post, Section 10](/deep-learning/en/nn-basics/#10-residual-connections)) addition. In the reference implementation LayerNorm acts only on the last dimension ($$d$$), that is, the vector of each token is normalized separately. The definition of LayerNorm is in the PyTorch documentation [nn.LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html#torch.nn.LayerNorm); the reference implementation writes its own `LayerNorm` class, which does the same thing.

#### 3) Position-wise feed-forward network

Next comes the position-wise feed-forward network (position-wise feed-forward network, also called point-wise): two Linear layers with a ReLU in between. It is **likewise followed by a residual connection** and LayerNorm.

In formulas, $$\text{FFN}(x)=\max(0,\,xW_1+b_1)W_2+b_2$$. The dimension between the two Linear layers is raised: in the paper the first Linear is $$d \times d_{ff}$$ and the second is $$d_{ff} \times d$$, with $$d = 512$$ and $$d_{ff} = 2048$$, that is, the middle layer is 4 times the input. The attention layer is only responsible for mixing information between tokens and is itself a linear weighting; the FFN applies a nonlinear transformation to each token independently, and the increase in dimension gives this step more capacity. "Position-wise" means that the same FFN parameters are applied at every position, and positions do not interact.

#### Summary of the flow

All the operations after attention are as follows:

$$
\begin{aligned}
X &= X + \text{MultiHead}(X) \\
X &= \text{LayerNorm}(X) \\
X &= X + \text{FFN}(X)\\
X &= \text{LayerNorm}(X)
\end{aligned}
$$

The residual connection and LayerNorm are each used twice.

**The paper and the reference implementation place LayerNorm differently.** The formulas above are the form in the original paper: add the residual first and then apply LayerNorm, that is, $$X = \text{LayerNorm}(X + \text{Sublayer}(X))$$, called Post-LN. The `SublayerConnection` in the reference implementation [[5]](#ref-5) below, however, writes `x + dropout(sublayer(norm(x)))`, that is, LayerNorm is applied first to the input of the sublayer and then the residual is added: $$X = X + \text{Sublayer}(\text{LayerNorm}(X))$$, called Pre-LN. Pre-LN trains more stably, and later models such as GPT basically all use it; the price is that the result of the residual addition is not normalized, so both the Encoder and the Decoder need one more LayerNorm at the end (the `self.norm` in the code of [Section 3.7.3](#373-encoderlayer-and-encoder)).

#### Reference implementation

The code below is from [[5]](#ref-5).

Multi-head attention plus Add & Norm and the feed-forward network plus Add & Norm are the same pattern: a sublayer (sublayer) followed by an Add & Norm. So the reference implementation defines a `SublayerConnection` class, which holds the LayerNorm, the dropout (see [the neural network basics post, Section 8.3](/deep-learning/en/nn-basics/#83-dropout)) and the residual addition, and then takes the multi-head attention or the feed-forward network through the parameter `sublayer`.

```python
class SublayerConnection(nn.Module):
    "LayerNorm + sublayer + dropout + residual addition"

    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)          # acts on the last dimension only, size = d
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        # Pre-LN: norm first, then the sublayer (see the note above);
        # the sublayer can be multi-head attention or the feed-forward network
        return x + self.dropout(sublayer(self.norm(x)))

class PositionwiseFeedForward(nn.Module):
    "Implements FFN equation."

    def __init__(self, d_model, d_ff, dropout=0.1):
        # the middle layer is wider, e.g. d = 512, d_ff = 2048
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))

# usage in EncoderLayer (full code in Section 3.7.3)
self.sublayer = clones(SublayerConnection(size, dropout), 2)
x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))   # multi-head self-attention
x = self.sublayer[1](x, self.feed_forward)                         # feed-forward network
```

### 3.7 The complete Encoder implementation

This subsection combines the code of the previous subsections into the complete Encoder; the code is from [[5]](#ref-5). There is also an English-to-Chinese implementation based on [[5]](#ref-5), [Annotated-Transformer-English-to-Chinese-Translator](https://github.com/cuicaihao/Annotated-Transformer-English-to-Chinese-Translator), which adds more illustrations and can be used for reference.

The Encoder consists of $$L$$ EncoderLayers, and each EncoderLayer is made of the basic modules described above.

#### 3.7.1 Attention and multi-head attention

Use the `attention` function of [Section 3.4](#34-scaled-dot-product-attention-single-head) and the `clones` and `MultiHeadedAttention` of [Section 3.5](#35-multi-head-attention) directly; they are not repeated here.

#### 3.7.2 Implementing sublayer plus Add & Norm with SublayerConnection

Use the `SublayerConnection` and `PositionwiseFeedForward` of [Section 3.6](#36-operations-after-attention-in-the-encoder) directly: first create `SublayerConnection` instances, and pass in different sublayers when calling `forward()`.

#### 3.7.3 EncoderLayer and Encoder

One Encoder instance contains $$L$$ identical EncoderLayers.

```python
class EncoderLayer(nn.Module):
    """
    Two sublayers:
    1) multi-head self-attention -> SublayerConnection (LayerNorm, residual addition)
    2) feed-forward network -> SublayerConnection
    dropout is already inside SublayerConnection; only the rate is passed in here
    """

    def __init__(self, size, self_attn, feed_forward, dropout):
        # size = d, used by the LayerNorm in SublayerConnection; Encoder also reads layer.size
        # self_attn and feed_forward are modules built in advance
        super(EncoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)

    def forward(self, x, mask):
        # x: (B, T, d), mask: (B, 1, T), returns (B, T, d)
        # the second argument of SublayerConnection must be callable as sublayer(x),
        # so what is passed in is a function, not a computed result
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)

class Encoder(nn.Module):
    "The top-level Encoder: L identical EncoderLayers, L = 6 in the original paper"

    def __init__(self, layer, N):
        # layer is an EncoderLayer built in advance, N is the number of layers L
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask):
        # x: (B, T, d), mask: (B, 1, T), returns (B, T, d)
        for layer in self.layers:
            x = layer(x, mask)
        # this LayerNorm is not in the structure diagram: this code is Pre-LN
        # (see Section 3.6), so the result of the residual addition is not normalized;
        # one more is added at the end so that the output sent to the Decoder is normalized
        return self.norm(x)
```

#### 3.7.4 Creating an Encoder instance

The Encoder instance is created in `make_model`: `Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N)`. `make_model` also creates the Decoder, the Generator and the other modules; see [Section 3.9](#39-the-complete-transformer-implementation) for the full code.

### 3.8 The Decoder end to end

The Decoder is the right half of the structure diagram in [Section 3.1](#31-the-transformer-flow-chart): it is likewise a stack of $$L$$ identical layers (DecoderLayer), and each layer contains, from bottom to top, masked multi-head self-attention (Masked Multi-Head Attention), multi-head cross-attention and a feed-forward network, each followed by an Add & Norm; at the very top are the Linear and Softmax.

The characteristics of the Decoder:

- Like the Encoder, the core module of the Decoder is multi-head attention, except that each layer has two attention modules.
- Unlike the Encoder, the multi-head attention in the middle of the Decoder uses both the output of the Encoder and the output of the previous sublayer of the Decoder, to establish the association between the input sentence and the output sentence.
- Another difference is that **the Decoder predicts the next token word by word**, so it cannot see information from the future of the output sentence. When it predicts each word, it uses the Encoder's output for the **whole input sentence** (through cross-attention) and all the words the Decoder has generated so far. At inference time it can only generate one word after another; at training time the whole target sentence is fed in at once (teacher forcing), and the look-ahead mask guarantees that each position can see only the words before it, so training can be parallel without writing a loop.

#### 3.8.1 Data preprocessing

This is exactly the same as the data preprocessing before the Encoder ([Section 3.2](#32-data-preprocessing)), except that the vocabulary of the target language is used.

#### 3.8.2 The first multi-head attention (masked self-attention)

The first multi-head attention in the Decoder is still self-attention: Q, K and V all come from the Decoder input tgt, and the structure is exactly the same as the multi-head attention in the Encoder, the difference being the mask. The Decoder predicts word by word, using all the previous words each time to predict the next one; at training time, for parallelism, the whole target sentence is fed in at once, so after the scores (that is, $$QK^\top/\sqrt{d_h}$$) are computed and before softmax, the scores that involve future positions must be masked out.

For this the original paper introduces the look-ahead mask: add $$-\infty$$ to the upper-triangular elements of the scores (above the diagonal, that is, where the key comes after the query) and 0 to the other positions, and then apply softmax. Below is an example with 4 tokens (`<start> I am fine`):

$$
\underbrace{\begin{pmatrix}0.7&0.1&0.1&0.1\\0.1&0.6&0.2&0.1\\0.1&0.3&0.6&0.1\\0.1&0.3&0.3&0.3\end{pmatrix}}_{\text{scaled scores}}
+\underbrace{\begin{pmatrix}0&-\infty&-\infty&-\infty\\0&0&-\infty&-\infty\\0&0&0&-\infty\\0&0&0&0\end{pmatrix}}_{\text{look-ahead mask}}
=\begin{pmatrix}0.7&-\infty&-\infty&-\infty\\0.1&0.6&-\infty&-\infty\\0.1&0.3&0.6&-\infty\\0.1&0.3&0.3&0.3\end{pmatrix}
$$

$$
A=\text{softmax}(\cdot)=\begin{pmatrix}1&0&0&0\\0.378&0.622&0&0\\0.258&0.316&0.426&0\\0.214&0.262&0.262&0.262\end{pmatrix}
$$

Row $$i$$ is the attention weights of the $$i$$-th token: after masking, each row distributes weight only over itself and the earlier positions, and the sum is still 1. For example, row 2, where `I` is, attends only to `<start>` and `I`.

What is filled in here is $$-\infty$$ (-1e9 in the code) rather than 0, for the same reason as in step 4 of [Section 3.4](#34-scaled-dot-product-attention-single-head): after softmax, only $$e^{-\infty}=0$$ can make the weights at these positions 0.

The input of the Decoder also has pads, so the mask of the Decoder's self-attention must mask both the pads and the future positions. The several masks are used as follows:

- `src_mask` masks only the pads in the source sentence (for how the pad mask works see step 4 of [Section 3.4](#34-scaled-dot-product-attention-single-head)), and is used in the Encoder's self-attention and the Decoder's cross-attention (the K and V of cross-attention come from the Encoder, and what has to be masked are the pads in the source sentence). It is implemented as `src_mask = (src != pad).unsqueeze(-2)`, where `src` is the $$(B, S)$$ token id tensor obtained when the batch was built.
- `tgt_mask` is used only in the Decoder's self-attention. It has to mask both the pads in the target sentence and the future positions, and is equal to the result of an "and" of the pad mask and the look-ahead mask.

In the code, `torch.triu()` first gives an upper-triangular matrix, which is negated to give the lower-triangular look-ahead mask, and then an "and" with the pad mask gives `tgt_mask`:

```python
# src_mask for the Encoder: masks only pads, (B, 1, S)
src_mask = (src != pad).unsqueeze(-2)

# tgt_mask for the Decoder
def make_std_mask(tgt: torch.Tensor, pad: int) -> torch.Tensor:
    tgt_mask = (tgt != pad).unsqueeze(-2)                 # pad mask, (B, 1, T)
    # (B, 1, T) & (1, T, T): both sides broadcast to (B, T, T), then an element-wise
    # "and", masking pads and future positions at the same time
    tgt_mask = tgt_mask & subsequent_mask(tgt.size(-1)).type_as(tgt_mask.data)
    return tgt_mask                                       # (B, T, T)

def subsequent_mask(size):
    # look-ahead mask: lower triangle and diagonal are True, the rest False, (1, T, T)
    attn_shape = (1, size, size)
    # triu(diagonal=1) keeps only the 1s above the diagonal (excluding it);
    # negating gives the lower triangle
    subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(
        torch.uint8
    )
    return subsequent_mask == 0
```

#### 3.8.3 Cross-attention

The second attention in the Decoder is cross-attention (Cross-Attention), that is, the Multi-Head Attention in the middle of the right side of the structure diagram in Section 3.1, one of whose inputs comes from the Encoder on the left. Compared with self-attention, its Q and its K and V come from two different sequences, which is why it is called "cross".

Its computation is exactly the same as self-attention, with only two differences:

1. Q, K and V come from different places. Q comes from the Decoder (the output of the previous sublayer), and K and V come from the Encoder output memory (the $$x_2$$ in the figure below). The numbers of tokens on the two sides are generally unequal ($$T$$ and $$S$$), but that does not affect the computation, only the shapes of the intermediate results: $$QK^\top$$ and $$A$$ are $$T\times S$$, and the output is still $$T\times d_v$$.
2. The mask is different: it is the `src_mask` that masks the pads of the source sentence, which was covered in the previous subsection.

<figure><img src="/deep-learning/assets/transformer-study/cross-attention-shapes-raschka.png" alt="The shapes at each step of cross-attention"><figcaption>The shapes at each step of cross-attention: Q comes from x<sub>1</sub> (the Decoder side, n tokens), and K and V come from x<sub>2</sub> (the Encoder output, m tokens); what is marked *new* differs from self-attention. The n and m in the figure correspond to T and S in this post. Source: [3]</figcaption></figure>

#### 3.8.4 The implementation of the whole Decoder

The remaining modules in the Decoder, such as Add & Norm and the feed-forward network, work exactly like those in the Encoder, and are not repeated here.

In the code, similarly to the Encoder, the Decoder first defines a DecoderLayer, and then the Decoder contains $$L$$ identical DecoderLayers. Compared with EncoderLayer, DecoderLayer has one more sublayer of cross-attention plus Add & Norm (compare the right half of the structure diagram in 4.1).

```python
class DecoderLayer(nn.Module):
    """
    Three sublayers:
    1) multi-head self-attention (target sentence only, tgt_mask) -> SublayerConnection
    2) multi-head cross-attention (Q from the previous sublayer, K and V from the
       Encoder output memory, src_mask) -> SublayerConnection
    3) feed-forward network -> SublayerConnection
    """

    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        # size = d; self_attn, src_attn (cross-attention) and feed_forward are
        # modules built in advance
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        # x: (B, T, d), memory: (B, S, d), src_mask: (B, 1, S), tgt_mask: (B, T, T)
        # returns (B, T, d)
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, memory, memory, src_mask))
        return self.sublayer[2](x, self.feed_forward)

class Decoder(nn.Module):
    "The top-level Decoder: L identical DecoderLayers"

    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        # x: (B, T, d), memory: (B, S, d), src_mask: (B, 1, S), tgt_mask: (B, T, T)
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)   # as in the Encoder, Pre-LN needs a final LayerNorm
```

### 3.9 The complete Transformer implementation

Besides the Encoder and the Decoder, the Decoder is followed by a Linear and a Softmax (the top two modules of the structure diagram in 4.1), which the reference implementation together calls the Generator. It turns the $$(B, T, d)$$ output of the Decoder into $$(B, T, \lvert\mathcal V\rvert)$$, where $$\lvert\mathcal V\rvert$$ is the vocabulary size of the target language. The model predicts words by predicting probabilities: at every position it outputs a probability distribution over the whole vocabulary, and training wants the probability of the correct word to be the largest and those of the other words to be very small.

The whole Transformer is then made of the Encoder, the Decoder and the Generator. The code of the Generator and of the whole Transformer class:

```python
class Generator(nn.Module):
    "Linear projects d dimensions to the vocabulary size, then log_softmax"

    def __init__(self, d_model, vocab):
        super(Generator, self).__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        # x: (B, T, d) -> (B, T, |V|)
        # the output is log(softmax), so the loss in Section 3.10 uses KLDivLoss
        return F.log_softmax(self.proj(x), dim=-1)

class Transformer(nn.Module):
    """
    Encoder + Decoder + Generator.
    The reference implementation [5] names this class EncoderDecoder; here it is renamed
    Transformer (the English-to-Chinese implementation mentioned earlier names it so too)
    """

    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        # src_embed and tgt_embed are both nn.Sequential(Embeddings, PositionalEncoding)
        # generator is only stored, not called in forward; it is called explicitly from
        # outside (the loss in Section 3.10.2)
        super(Transformer, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def encode(self, src, src_mask):
        # src: token ids (B, S), src_mask: (B, 1, S), returns memory (B, S, d)
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        # memory: (B, S, d), tgt: token ids (B, T), tgt_mask: (B, T, T), returns (B, T, d)
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

    def forward(self, src, tgt, src_mask, tgt_mask):
        # Encoder -> Decoder only, without the Generator; returns (B, T, d)
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)
```

The code that builds the whole Transformer instance:

```python
def make_model(src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
    # src_vocab, tgt_vocab: source and target vocabulary sizes; N: number of layers L;
    # d_model: d; d_ff: FFN middle dimension; h: number of heads
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    pos_embed = PositionalEncoding(d_model, dropout)

    encoder = Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N)
    decoder = Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N)
    src_embed = nn.Sequential(Embeddings(d_model, src_vocab), pos_embed)
    tgt_embed = nn.Sequential(Embeddings(d_model, tgt_vocab), pos_embed)
    generator = Generator(d_model, tgt_vocab)

    model = Transformer(encoder, decoder, src_embed, tgt_embed, generator)

    # initialization in the reference implementation:
    # all matrix parameters use the Xavier (Glorot) uniform distribution
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model
```

### 3.10 Loss function

#### 3.10.1 Label smoothing loss

Label Smoothing comes from Szegedy et al. *Rethinking the Inception Architecture for Computer Vision* ([arXiv:1512.00567](https://arxiv.org/abs/1512.00567)), and the original Transformer paper used $$\epsilon_{ls}=0.1$$ in training [[1]](#ref-1).

The model predicts a probability distribution over the whole vocabulary at every position, and we want the probability of the correct word to be the largest and the rest as small as possible. Let the vocabulary size be $$\lvert\mathcal V\rvert$$ and the id of the correct word be $$j$$; the most direct target distribution $$y$$ is a one-hot vector: position $$j$$ is 1 and the rest are 0. We can then compute the loss between the model's prediction $$\hat y$$ and this target distribution, for example using the KL divergence (see [the math foundations post, Section 7.2](/deep-learning/en/math-foundation/#72-kl-divergence)) to measure the difference between two distributions (see the PyTorch documentation [KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html#kldivloss)).

For example, with $$\lvert\mathcal V\rvert=8$$ and $$j=3$$, $$y = [0,0,0,1,0,0,0,0]$$.

The problem is that a one-hot target requires the probability at the correct position to equal 1, which can be reached only when the logits (see [the neural network basics post, Section 4.1](/deep-learning/en/nn-basics/#41-logits-and-softmax)) tend to infinity, and the model is pushed toward over-confidence, which easily overfits and generalizes worse. Label Smoothing instead uses a smoothed target distribution $$y'$$: the value at the correct position is a confidence slightly below 1, for example 0.9; the position of the pad is still 0; and the other positions get a very small value $$\epsilon_{ls}/(\lvert\mathcal V\rvert-2)$$, where $$\epsilon_{ls} = 1 - \text{confidence}$$, which is 0.1 here. The denominator subtracts 2 to remove the two positions of the pad and the correct word, so that the whole distribution still sums to 1.

Taking the example above again, with the id of pad being 0, the smoothed distribution is $$y'=[0,\ 0.0167,\ 0.0167,\ 0.9,\ 0.0167,\ 0.0167,\ 0.0167,\ 0.0167]$$.

The smoothed target no longer requires the probability at the correct position to be 1, which amounts to a kind of regularization (see [the neural network basics post, Section 8.2](/deep-learning/en/nn-basics/#82-regularization-l2-and-l1)). The observation of the original paper [[1]](#ref-1) is that label smoothing makes the model's perplexity (see [the LLM basics post, Section 3.2](/deep-learning/llm-basics/#32-训练目标交叉熵和困惑度)) worse (the model is more "unsure" about its predictions), but the translation accuracy and the BLEU score are higher.

```python
class LabelSmoothing(nn.Module):
    "Implement label smoothing."

    def __init__(self, size, padding_idx, smoothing=0.0):
        # size: vocabulary size |V| (not d); padding_idx: id of pad, usually 0;
        # smoothing: ε_ls, usually 0.1
        super(LabelSmoothing, self).__init__()
        # KLDivLoss requires log-probabilities as input and probabilities as target;
        # reduction="sum" sums over all elements
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing   # target probability of the correct word
        self.smoothing = smoothing
        self.size = size
        self.true_dist = None               # keep the smoothed target for inspection

    def forward(self, x, target):
        # x: (N_tok, |V|), log-probabilities from the Generator;
        # target: (N_tok,), ids of the correct words
        # before the call, the batch and sequence dims have been merged:
        # (B, T, |V|) -> (B*T, |V|), (B, T) -> (B*T,)
        assert x.size(1) == self.size
        true_dist = x.data.clone()
        # fill every position with ε/(|V|-2) first; e.g. ε = 0.1, |V| = 10000 gives ~1e-5
        true_dist.fill_(self.smoothing / (self.size - 2))
        # in each row set the position of the correct word to confidence:
        # true_dist[i, target[i]] = confidence
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        # set the pad column to 0
        true_dist[:, self.padding_idx] = 0
        # rows whose target is itself pad (the padded positions) are set to 0 entirely
        # and do not take part in the loss
        mask = torch.nonzero(target.data == self.padding_idx)
        if mask.dim() > 0:
            true_dist.index_fill_(0, mask.squeeze(), 0.0)
        self.true_dist = true_dist
        # x is already log-probabilities (the Generator ends with log_softmax) and
        # true_dist is ordinary probabilities, exactly what KLDivLoss requires
        return self.criterion(x, true_dist)
```

#### 3.10.2 The final loss implementation

The reference implementation [[5]](#ref-5) wraps the final loss computation in a `SimpleLossCompute` class and implements `__call__()`, so that its instances can be called like an ordinary loss function. At initialization it is also given the Generator, so `__call__()` also does the forward computation of the Generator (the Generator can instead be put into the `forward()` of the Transformer, and the two ways give the same result). To use it, first create a `LabelSmoothing` instance and then pass it to `SimpleLossCompute`. Because the Generator is called here, the `x` passed in is the output of the Decoder (that is, the input of the Generator), with shape $$(B, T, d)$$.

```python
class SimpleLossCompute:
    """
    Wraps the Generator, the loss function and the optimizer together:
    1) training and validation have the same flow, except that training has an
       optimizer; just build two instances
    2) generator, criterion and optimizer are initialized once, and then called
       directly for every batch
    """

    def __init__(self, generator, criterion, opt=None):
        # generator: Generator; criterion: usually LabelSmoothing;
        # opt: optimizer, None for validation
        self.generator = generator
        self.criterion = criterion
        self.opt = opt

    def __call__(self, x, y, norm_factor):
        # x: (B, T, d), Decoder output; y: (B, T), target token ids;
        # norm_factor: usually the number of tokens in the batch
        # returns a scalar loss. It is defined as __call__ so it can be called like a
        # function: loss = sc(x, y, norm_factor)
        x = self.generator(x)   # (B, T, |V|), the Generator is called here
        # merge the batch and sequence dims before computing the loss, then divide by
        # the number of tokens to get the average loss per token, so the gradient
        # size does not change with the number of tokens in the batch
        loss = (
            self.criterion(x.contiguous().view(-1, x.size(-1)), y.contiguous().view(-1))
            / norm_factor
        )
        # backpropagate and update the parameters only when opt is passed (training)
        if self.opt is not None:
            loss.backward()
            self.opt.step()
            self.opt.optimizer.zero_grad()
        # return the total loss (multiplied back by norm_factor), which makes it easy
        # to sum the losses over all batches
        return loss.item() * norm_factor
```

The input `x` of the loss is the output of the Transformer, and `y` is the target. Specifically, at training time, for one batch we already know:

1. The entire content of the source sentence. For English-to-Chinese translation, the source sentence is the English sentence, that is, `batch.src`.
2. All the words of the target sentence before position $$t$$ (counting from 0), that is, `batch.tgt[:, 0:t]`. At training time the real history words are fed in rather than the model's own predictions, a practice called teacher forcing.

What is to be predicted is the word of the target sentence at position $$t$$, that is, `batch.tgt[:, t]`.

The implementation puts the prediction targets of all positions together: the input is `batch.tgt[:, :-1]` and the target is `batch.tgt[:, 1:]`, shifted by one position from each other, so the target of each position is its next word. This is the `y` in `loss(x, y)` (`batch.tgt_y` in the reference implementation), and it means no loop is needed: one forward pass computes the loss of all positions. At inference time ([Section 3.11](#311-inference)) only the prediction of the last position is taken, that is, `out[:, -1]`.

```python
# define the loss instance in advance
loss_compute = SimpleLossCompute(self.model.generator, criterion, opt=self.optimizer)

def run_epoch(self, data, loss_compute):
    # data: batch iterator; loss_compute: the SimpleLossCompute above
    # returns the average loss per token
    start = time.time()
    total_loss = 0
    tokens = 0
    total_tokens = 0
    batch_interval = 50
    for i, batch in enumerate(data):
        batch = batch.to(self.device)
        out = self.model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        # batch.tgt_y is the target shifted by one position, tgt[:, 1:]
        loss = loss_compute(out, batch.tgt_y, batch.ntokens)
        total_loss += loss
        total_tokens += batch.ntokens
        tokens += batch.ntokens
        if i % batch_interval == 1:
            elapsed = time.time() - start
            print(
                f"  Epoch {self.current_epoch}, Batch {i}, tokens {batch.ntokens}, "
                f"tokens/sec {tokens / elapsed:.3f}, loss {loss / batch.ntokens:.3f}"
            )
            start = time.time()
            tokens = 0

    return total_loss / total_tokens
```

### 3.11 Inference

At inference time there is no target sentence, and the Decoder can only generate words one at a time (autoregressive, autoregressive). The implementation below uses the simplest greedy decoding: at each step take the word with the highest probability (the original paper uses beam search). A few points to note:

- The Generator is not in the `forward()` of the Transformer class, and `decode()` returns only the Decoder output `out`, of shape $$(B, T, d)$$; the Generator must be called explicitly to get predictions over the vocabulary. At inference time only the prediction of the last position (the word currently being generated) is needed, that is, `out[:, -1]`, which has shape $$(B, \lvert\mathcal V\rvert)$$ after the Generator, and the position with the highest probability is the word generated at this step.
- Inference is a loop: each time, all the words generated so far are used to predict the next word, which is concatenated after the generated sequence, and then the next one is predicted. The number of iterations is determined by `max_len` (50 in the code below): starting from `<bos>`, at most `max_len - 1` more words are generated, and it can also stop early once all sentences have generated `<eos>` (the code below does not do this). `<eos>` is the end-of-sentence token added at the end of every sentence when the training data was built; after inference, find the first `<eos>` from left to right, and the words before it are the final output sentence.

An example of an inference implementation:

```python
def evaluate(self, src, pad=0, bos_id=2, max_len=50):
    # src: token id tensor (B, S); max_len: maximum output length (including the
    # leading <bos>)
    # returns token ids (B, max_len); each row must be truncated at the first <eos>
    self.model.eval()
    with torch.no_grad():
        src = src.to(self.device)
        src_mask = (src != pad).unsqueeze(-2)              # (B, 1, S)
        memory = self.model.encode(src, src_mask)          # (B, S, d), Encoder runs once
        # every sentence starts with <bos>, (B, 1)
        tgt = torch.full((src.size(0), 1), bos_id, dtype=src.dtype, device=src.device)
        for t in range(max_len - 1):
            tgt_mask = subsequent_mask(tgt.size(-1)).type_as(src.data).to(src.device)
            out = self.model.decode(memory, src_mask, tgt, tgt_mask)   # (B, cur_len, d)
            # the output at position i predicts the (i + 1)-th word, so take the last one
            prob = self.model.generator(out[:, -1])                    # (B, |V|)
            _, next_word = torch.max(prob, dim=1)                      # (B,)
            tgt = torch.cat([tgt, next_word.unsqueeze(-1)], dim=1)     # length plus 1

    return tgt
```

## 4. Summary

The table below summarizes the whole Transformer in the order the data flows (taking machine translation and the default hyperparameters of the reference implementation as the example):

| Step | Computation | Shape change |
|---|---|---|
| 1. Input | Token ids of the source and target sentences, padded with pad at the end | src $$(B, S)$$, tgt $$(B, T)$$ |
| 2. Embedding + positional encoding | $$X = \text{Embed}(\text{ids})\cdot\sqrt{d} + PE$$ | $$(B, S) \to (B, S, d)$$ |
| 3. Encoder ($$L$$ layers) | Each layer: Self-Attention (src_mask masks pads) → Add & Norm → FFN → Add & Norm | Shape unchanged, output memory $$(B, S, d)$$ |
| 4. Decoder ($$L$$ layers) | Each layer: Masked Self-Attention (tgt_mask masks pads and future positions) → Add & Norm → Cross-Attention (Q from the Decoder, K and V from memory) → Add & Norm → FFN → Add & Norm | $$(B, T, d)$$ |
| 5. Generator | Linear projection to the vocabulary + log_softmax | $$(B, T, d) \to (B, T, \lvert\mathcal V\rvert)$$ |
| 6. Training | Input tgt[:, :-1], predict tgt[:, 1:] (teacher forcing); Label Smoothing + KL divergence loss, normalized by the number of tokens | A scalar loss |
| 7. Inference | The Encoder runs only once; the Decoder starts from `<bos>`, at each step takes the prediction of the last position, appends it to the input and continues, until `<eos>` or the maximum length | tgt length plus 1 at each step |

The same set of computations is inside every attention module:

$$
\text{MultiHead}(Q,K,V)=\text{Concat}(\text{head}_1,\ldots,\text{head}_h)\,W^O,\qquad
\text{head}_i=\text{softmax}\!\Big(\frac{QW_i^Q\,(KW_i^K)^\top}{\sqrt{d_h}}+M\Big)\,VW_i^V
$$

$$M$$ is the mask: 0 at allowed positions and $$-\infty$$ at masked positions.

## 5. Self-check

1. What are the two main problems of doing seq2seq with an RNN? How does attention solve them?
2. Write the formula of scaled dot-product attention. Why divide by $$\sqrt{d_h}$$?
3. Where do $$Q$$, $$K$$ and $$V$$ come from? What are they in the Encoder's self-attention, the Decoder's masked self-attention and the cross-attention?
4. How does the parameter count of multi-head attention compare with that of single-head? What are the benefits of multiple heads?
5. Why is positional encoding needed? What properties does the sin/cos encoding have?
6. What is the difference between Post-LN and Pre-LN? Why does Pre-LN need one more LayerNorm at the end?
7. What do the masks of the Encoder and the Decoder each mask? Why fill the masked positions with a very large negative number rather than 0?
8. Why can the Decoder process a whole sentence in parallel at training time? Why not at inference time?
9. Why are the Decoder's input and prediction target shifted by one position?
10. When the Generator outputs log_softmax, why does the loss use `KLDivLoss` rather than `CrossEntropyLoss`?

<details markdown="1">
<summary>Reference answers</summary>

1. First, the hidden states must be computed step by step and cannot be parallelized; second, the whole input is squeezed into a fixed-length vector and the information of long sentences is lost. Attention lets every output position access all input positions directly and weight them by relevance; the Transformer then removes the RNN and uses only attention, and training can be fully parallel.
2. $$\operatorname{softmax}(QK^\top / \sqrt{d_h})\,V$$. When the dimensions of $$q$$ and $$k$$ are independent with variance 1, the variance of the dot product is $$d_h$$; without scaling, a large $$d_h$$ makes the dot products very large, softmax becomes nearly one-hot, and the gradient is almost 0. Dividing by $$\sqrt{d_h}$$ brings the variance back to 1.
3. All of them are the input multiplied by their own projection matrices. Encoder self-attention: all three come from the source sentence. Decoder masked self-attention: all three come from the target sentence (the part generated so far). Cross-attention: $$Q$$ comes from the Decoder, and $$K$$ and $$V$$ come from the Encoder output memory.
4. The same. The Q, K and V projections of the multi-head version are each $$h$$ matrices of $$d\times d_h$$, which put together are each $$d\times d$$, plus the output projection $$W^O$$ ($$d\times d$$), for $$4d^2$$ weights in total (not counting biases), the same as a $$d$$-dimensional single-head attention with an output projection. The benefit is that each head can attend to a different kind of relation in a different subspace.
5. Self-attention without positional encoding is permutation-equivariant: shuffle the input order and the output of every token does not change, it just moves with the token, so the model cannot tell word order. The sin/cos encoding needs no training; for a fixed relative offset, the encodings of two positions are related by a linear transformation (a rotation), so the model can easily learn relative positions.
6. Post-LN applies LayerNorm after the residual addition; Pre-LN applies it before the sublayer, so the residual path has no normalization and training is more stable. Precisely because the residual path has no normalization, the final output has not been normalized, so one more LayerNorm is added at the end of the Encoder / Decoder.
7. The Encoder masks only pads; the Decoder's self-attention masks pads and future positions. With 0, $$e^0 = 1$$ and the masked positions still get weight; with a very large negative number, the weight after softmax is close to 0.
8. At training time the whole target sentence is known (teacher forcing), and the look-ahead mask guarantees that each position sees only the words before it, so one forward pass computes the predictions of all positions. At inference time the later words do not exist yet, so one word must be generated, appended to the input, and then the next one generated.
9. The output at position $$i$$ must predict the $$(i + 1)$$-th word: the input is tgt[:, :-1] (starting from `<bos>`) and the target is tgt[:, 1:] (ending at `<eos>`).
10. `KLDivLoss` requires the input to be already in log space, which fits log_softmax and the target distribution after label smoothing. `CrossEntropyLoss` does a log_softmax internally, and if the Generator has already done one it would be repeated.

</details>

## 6. Key takeaways

1. An RNN must compute hidden states step by step and cannot parallelize, and the whole input is compressed into a fixed-length vector; attention lets every position access all positions directly, and the Transformer goes further, removing the RNN and using only attention.
2. Scaled dot-product attention: $$\text{softmax}(QK^\top/\sqrt{d_h})V$$. Dividing by $$\sqrt{d_h}$$ keeps the variance of the dot products near 1, which avoids softmax saturation and vanishing gradients.
3. Multi-head attention splits $$d$$ into $$h$$ heads of $$d_h$$ dimensions, each computes attention separately, the results are concatenated and pass through one Linear; the parameter count is $$4d^2$$, the same as single-head attention with an output projection, but each head can attend to a different kind of relation.
4. Self-attention without positional encoding is permutation-equivariant and cannot tell word order, so positional encoding must be added to the input; the original paper uses a fixed sin/cos encoding, which needs no training.
5. Every sublayer is wrapped in a residual connection and LayerNorm; the original paper is Post-LN, while the reference implementation and most later models use Pre-LN, which needs one more LayerNorm at the end of the Encoder / Decoder.
6. The Encoder's mask masks only pads; the Decoder's self-attention mask masks both pads and future positions; Cross-Attention uses src_mask.
7. At training time the whole sentence is processed in parallel (teacher forcing + look-ahead mask), while at inference time words can only be generated one by one.

> **Pitfalls**
> - The mask is applied to the scores before softmax, and masked positions are filled with a very large negative number (-1e9), not 0: with 0, $$e^0=1$$ and the masked positions still get weight.
> - Softmax runs over the last dimension (the key dimension), and the weights of each row (each query) sum to 1.
> - After `transpose` you must call `contiguous()` before `view`, otherwise it raises an error; you can also use `reshape` directly.
> - The mask shape must be broadcastable to the scores: src_mask is $$(B, 1, S)$$ and tgt_mask is $$(B, T, T)$$, and with multiple heads one more `unsqueeze(1)` adds the head dimension.
> - The output of the Embedding is multiplied by $$\sqrt{d}$$ before the positional encoding is added. The original paper gives no reason; a common explanation is to make the magnitude of the embedding comparable to that of the positional encoding, so the positional encoding does not drown out the information of the word.
> - At training time the Decoder's input and prediction target are shifted by one position: the input is tgt[:, :-1] and the target is tgt[:, 1:].
> - In the reference implementation the Generator outputs log_softmax, so the loss uses `nn.KLDivLoss` (which requires input in log space); if you switch to `nn.CrossEntropyLoss`, the Generator must no longer do log_softmax.
> - Words not in the vocabulary are mapped to `<unk>`, which is a normal token and must not be masked out together with pad.
