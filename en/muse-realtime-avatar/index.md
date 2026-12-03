---
date: 2026-11-26 12:07:00 -0800
tags: [Diffusion, DiT, DMD, Self-Forcing, Distillation, "Video & Avatar"]
keywords: >-
  Audio-driven causal DiT, speech VQ tokens, KV cache, Self-Forcing, DMD distillation, real-time 25 fps inference.
summary: >-
  A teardown of the network architecture behind Meta Muse's real-time avatar: how speech tokens drive both voice and video, the inputs, outputs and tensor shapes of every module in the block-causal DiT, the reference-image anchor and rolling KV cache, and how Self-Forcing + DMD distill a 40-step teacher into a 2-step real-time student. Paper-style diagrams separate what the blog states from what we infer.
layout: note
lang: en
title: "Meta Muse Realtime Avatar, explained"
description: "Meta Muse realtime avatar: the network architecture of the audio-driven block-causal DiT, Self-Forcing + DMD distillation, and the engineering behind 25 fps real-time inference."
---

<style>
.note-article{--card:#fff;--fg:#202124;--muted:#667085;--line:#e6e8eb;--code:#f3f5f7;
--accent:#2f5d8a;--accent-soft:#e6eef6;--warm:#b5651d;--warm-soft:#f8ece0;--green:#3f7a4f;--green-soft:#e5f1e7;
--violet:#6a4c93;--violet-soft:#efe8f6;--blog:#2f5d8a;--infer:#b5651d;
--sans:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;--mono:"SF Mono",Menlo,Consolas,monospace}
.note-article td.mono{font-family:var(--mono);font-size:13px;white-space:nowrap}
.note-article .meta{color:var(--muted);font-size:14px}
.note-article figure{max-width:none}
.note-article .tag{display:inline-block;font-size:12px;line-height:1;padding:4px 7px;border-radius:4px;vertical-align:2px;font-weight:600;white-space:nowrap}
.note-article .tag.b{background:var(--accent-soft);color:var(--blog)}
.note-article .tag.i{background:var(--warm-soft);color:var(--infer)}
.note-article .legend{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px;font-size:15px}
.note-article .tldr{background:var(--accent-soft);border-left:4px solid var(--accent);padding:14px 18px;border-radius:0 8px 8px 0}
.note-article .tldr ol{margin:.4em 0 0;padding-left:1.3em}
.note-article figure{margin:2em 0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px 18px 10px}
.note-article figure svg{width:100%;height:auto;display:block}
.note-article figcaption{font-size:14px;color:var(--muted);margin-top:10px;line-height:1.6}
.note-article figcaption b{color:var(--fg)}
.note-article svg text{font-family:var(--sans);fill:var(--fg)}
.note-article svg .sm{font-size:11.5px;fill:var(--muted)}
.note-article svg .xs{font-size:10.5px;fill:var(--muted)}
.note-article svg .mono{font-family:var(--mono);font-size:11px;fill:var(--muted)}
.note-article svg .ttl{font-size:14px;font-weight:700}
.note-article svg .lbl{font-size:13px;font-weight:600}
.note-article svg .box{fill:var(--card);stroke:var(--fg);stroke-width:1.3}
.note-article svg .io{fill:var(--code);stroke:var(--muted);stroke-width:1.2}
.note-article svg .blue{fill:var(--accent-soft);stroke:var(--accent);stroke-width:1.5}
.note-article svg .warm{fill:var(--warm-soft);stroke:var(--warm);stroke-width:1.5}
.note-article svg .green{fill:var(--green-soft);stroke:var(--green);stroke-width:1.5}
.note-article svg .violet{fill:var(--violet-soft);stroke:var(--violet);stroke-width:1.5}
.note-article svg .grey{fill:var(--code);stroke:var(--line);stroke-width:1.2}
.note-article svg .dash{stroke-dasharray:5 4}
.note-article svg .group{fill:none;stroke:var(--muted);stroke-width:1.1;stroke-dasharray:3 3}
.note-article svg .arr{fill:none;stroke:var(--fg);stroke-width:1.4}
.note-article svg .arr.a{stroke:var(--accent)}
.note-article svg .arr.w{stroke:var(--warm)}
.note-article svg .arr.g{stroke:var(--green)}
.note-article svg .arr.v{stroke:var(--violet)}
.note-article svg .ah{fill:var(--fg)}
.note-article svg .ah.a{fill:var(--accent)} .note-article svg .ah.w{fill:var(--warm)} .note-article svg .ah.g{fill:var(--green)} .note-article svg .ah.v{fill:var(--violet)}
</style>

<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
 <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah a" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah w" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah g" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah v" d="M0,0 L10,5 L0,10 z"/></marker>
</defs></svg>

# Meta Muse Realtime Avatar, explained

<p class="meta">Based on Meta's official blog post <a href="https://research.meta.ai/blog/bringing-your-muse-to-life">Bringing Your Muse to Life</a> (2026-09-23) and the product announcement <a href="https://about.fb.com/news/2026/11/introducing-muse-ai-voice-expressive-avatars/">Give Your Muse a Voice</a> (2026-11-05), combined with inferences drawn from public papers.</p>

<div class="legend">
<b>Labeling convention</b>: <span class="tag b">Blog</span> means the blog states it explicitly; <span class="tag i">Inferred</span> means the blog does not say so, and we infer it from related papers and engineering common sense, with a confidence level (high / medium / low) in parentheses.
In the diagrams, <b>solid boxes</b> = stated in the blog, <b>dashed boxes</b> = inferred. The blog gives no authors, paper citations, parameter counts or training-data description, so everything about those is inferred.
We do not reproduce the blog's original figures here; follow the links to see them.
</div>

## References

The factual parts of this post come from Meta's technical blog [[1]](#ref-1) and product announcement [[2]](#ref-2). The blog cites no papers and names no authors; the text only mentions self-forcing, distribution matching distillation, classifier-free guidance, Diffusion Transformer, NVIDIA CUDA Graph and 4-bit quantization-aware training. Its only external links are to the comparison systems [Runway Characters](https://runway.com/product/characters) and [HeyGen LiveAvatar](https://www.liveavatar.com/), and to [Meta Video Seal](https://aidemos.meta.com/videoseal/). Specific sources are cited in the text as [n].

**Official sources**

- <a id="ref-1"></a>**[1] Technical blog**: Meta AI Research. *Bringing Your Muse to Life*. 2026-09-23. [research.meta.ai](https://research.meta.ai/blog/bringing-your-muse-to-life). Everything in this post tagged <span class="tag b">Blog</span> comes from here.
- <a id="ref-2"></a>**[2] Product announcement**: Meta. *Give Your Muse a Voice*. 2026-11-05. [about.fb.com](https://about.fb.com/news/2026/11/introducing-muse-ai-voice-expressive-avatars/). Availability and product features such as interruptibility.

**Additional literature** (not cited by the blog; used in this post for explanation and comparison)

- <a id="ref-3"></a>**[3] DMD**: Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman, Taesung Park. *One-step Diffusion with Distribution Matching Distillation*. CVPR 2024. [arXiv:2311.18828](https://arxiv.org/abs/2311.18828). Distribution matching distillation, the loss for training the student.
- <a id="ref-4"></a>**[4] DMD2**: Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman. *Improved Distribution Matching Distillation for Fast Image Synthesis*. NeurIPS 2024. [arXiv:2405.14867](https://arxiv.org/abs/2405.14867). Drops the regression loss, adds a GAN loss, and uses a multi-step student.
- <a id="ref-5"></a>**[5] CausVid**: Tianwei Yin, Qiang Zhang, Richard Zhang, William T. Freeman, Frédo Durand, Eli Shechtman, Xun Huang. *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models*. CVPR 2025. [arXiv:2412.07772](https://arxiv.org/abs/2412.07772). The framework for distilling a bidirectional teacher into a block-causal student; the training pipeline we infer in Section 7 follows it.
- <a id="ref-6"></a>**[6] Self-Forcing**: Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, Eli Shechtman. *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*. NeurIPS 2025. [arXiv:2506.08009](https://arxiv.org/abs/2506.08009). The training method named in the blog.
- <a id="ref-7"></a>**[7] Movie Gen**: Adam Polyak et al. *Movie Gen: A Cast of Media Foundation Models*. 2024. [arXiv:2410.13720](https://arxiv.org/abs/2410.13720). Meta's video foundation model (spatiotemporal VAE + DiT + flow matching), the inferred base.
- <a id="ref-8"></a>**[8] Wan**: Team Wan et al. *Wan: Open and Advanced Large-Scale Video Generative Models*. 2025. [arXiv:2503.20314](https://arxiv.org/abs/2503.20314). An open video model; the reference for the causal 3D VAE.
- <a id="ref-9"></a>**[9] MoCha**: Cong Wei et al. *MoCha: Towards Movie-Grade Talking Character Synthesis*. 2025. [arXiv:2503.23307](https://arxiv.org/abs/2503.23307). Meta's speech-driven character generation, a likely technical predecessor.
- <a id="ref-10"></a>**[10] OmniHuman-1**: Gaojie Lin, Jianwen Jiang, Jiaqi Yang, Zerong Zheng, Chao Liang. *OmniHuman-1: Rethinking the Scaling-Up of One-Stage Conditioned Human Animation Models*. ICCV 2025. [arXiv:2502.01061](https://arxiv.org/abs/2502.01061). A non-real-time audio-driven DiT avatar; the reference for multi-condition CFG and audio injection.
- <a id="ref-11"></a>**[11] Hallo3**: Jiahao Cui et al. *Hallo3: Highly Dynamic and Realistic Portrait Image Animation with Video Diffusion Transformer*. 2024. [arXiv:2412.00733](https://arxiv.org/abs/2412.00733). Same as above.
- <a id="ref-12"></a>**[12] Audio2Photoreal**: Evonne Ng, Javier Romero, Timur Bagautdinov, Shaojie Bai, Trevor Darrell, Angjoo Kanazawa, Alexander Richard. *From Audio to Photoreal Embodiment: Synthesizing Humans in Conversations*. 2024. [arXiv:2401.01885](https://arxiv.org/abs/2401.01885). The alternative route of "audio → 3D motion → neural rendering".
- <a id="ref-13"></a>**[13] Seamless Interaction**: Vasu Agrawal et al. *Seamless Interaction: Dyadic Audiovisual Motion Modeling and Large-Scale Dataset*. 2025. [arXiv:2506.22554](https://arxiv.org/abs/2506.22554). Meta FAIR's two-person conversation dataset (4000+ hours), a likely data source.
- <a id="ref-14"></a>**[14] StreamingLLM**: Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453). Attention sinks and the rolling KV cache, used to explain memory-aware positional encodings.
- <a id="ref-15"></a>**[15] AvatarForcing**: Liyuan Cui, Wentao Hu, Wenyuan Zhang, Zesong Yang, Fan Shi, Xiaoqiang Liu. *AvatarForcing: One-Step Streaming Talking Avatars via Local-Future Sliding-Window Denoising*. 2026. [arXiv:2603.14331](https://arxiv.org/abs/2603.14331). A public streaming avatar system, compared in Section 9.6.
- <a id="ref-16"></a>**[16] LiveTalk**: Ethan Chern, Zhulin Hu, Bohao Tang, Jiadi Su, Steffi Chern, Zhijie Deng, Pengfei Liu. *LiveTalk: Real-Time Multimodal Interactive Video Diffusion via Improved On-Policy Distillation*. 2025. [arXiv:2512.23576](https://arxiv.org/abs/2512.23576). Same as above.
- <a id="ref-17"></a>**[17] FlowAct-R1**: Lizhen Wang et al. *FlowAct-R1: Towards Interactive Humanoid Video Generation*. 2026. [arXiv:2601.10103](https://arxiv.org/abs/2601.10103). Same as above.
- <a id="ref-18"></a>**[18] DynaForcing**: Yubo Huang, Sirui Zhao, Xinchen Yao, Zhengye Zhang, Jinyang Huang, Fengqi Cui, Shiwei Wu, Enhong Chen. *DynaForcing: Overcoming Dynamic Collapse in Self-Forcing Distillation for Streaming Avatar Generation*. ACM MM 2026. [arXiv:2608.17707](https://arxiv.org/abs/2608.17707). The problem of weakened motion when distilling avatars with Self-Forcing + DMD.
- <a id="ref-19"></a>**[19] News coverage**: [Unite.AI](https://unite.ai/meta-brings-real-time-voice-and-expressive-avatars-to-muse), [PPC Land](https://ppc.land/metas-muse-gains-voice-and-avatars-in-the-us-not-yet-in-canada/), [DataStudios](https://www.datastudios.org/post/meta-muse-voice-conversations-expressive-avatars-us), [TokenPost](https://www.tokenpost.com/news/technology/51138). Product-level information such as the hundred-plus voices, interruptibility and compute cost.

## Background

This section covers the background you need for the rest of the post, and uses a back-of-the-envelope compute budget to show the problem Muse has to solve.

### Prerequisites

- **Diffusion Transformer (DiT)**: cut the latent into patch tokens and denoise with a Transformer, with the diffusion time modulating every layer through adaLN. See [the DiT post, Section 3](/deep-learning/en/dit/#3-overall-structure-and-forward-pass).
- **Flow matching**: a straight path from data to noise, with the network predicting the velocity $$v$$. See [the flow matching post](/deep-learning/en/flow-matching/).
- **Few-step distillation and causal video diffusion**: multi-condition CFG, DMD, CausVid, Self-Forcing and 4-bit quantization are derived in full in [the real-time video diffusion post](/deep-learning/en/fast-video-diffusion/); this post only covers how Muse combines them.
- **KV cache**: cache the K and V of past tokens during autoregressive generation; see the efficient inference post, Section 3.

### Intuition

The traditional avatar pipeline is "speech → 3D face or skeletal animation → rendering", and every stage is a separate model. Muse takes a different approach: it treats the avatar as a **video that keeps being generated as it speaks**. A speech model outputs a stream of discrete tokens; one branch decodes it into sound, and the other directly drives a video diffusion model. The video model generates 8 frames (320 ms) at a time and looks only at the reference image and the few blocks it just generated, so it can keep generating no matter how long the conversation lasts. Figure 1 (Section 3) shows the whole pipeline.

### A compute budget

All numbers below come from the blog [[1]](#ref-1). The output is 25 fps with 8 frames per block, so each block plays for $$8/25 = 0.32$$ seconds, and generating a block must take less than 320 ms.

- The teacher model needs 40 steps × 3 CFG branches = 120 network calls per block, while the student needs only 2, a 60× reduction.
- A single session on a GB200 spends 20 ms per block, and $$320 / 20 = 16$$, a 16× real-time margin.
- One GB200 runs 12 sessions: $$12 \times 20 = 240$$ ms, 75% of the 320 ms budget, leaving the rest for scheduling and jitter (this step is inferred).

### A minimal runnable example

The code below builds the block-causal attention mask from Figure 3(b) (a reference block + 3 history blocks + the current block, with each block shrunk to 1–2 tokens) and recomputes the budget above:

```python
import numpy as np

# Tokens per block: reference + 3 history blocks + current block
# (about 1344 and 2688 in the real model; shrunk here)
sizes = [1, 2, 2, 2, 2]
block = np.repeat(np.arange(len(sizes)), sizes)    # block index of each token; reference is 0
q, k = block[:, None], block[None, :]
# bidirectional within a block, past-only across blocks;
# the reference has the smallest index, so every block sees it
mask = k <= q
print(mask.astype(int))

# Budget: 25 fps, 8 frames per block, 20 ms compute per block
fps, frames, compute_ms = 25, 8, 20
budget_ms = frames / fps * 1000                     # playback time of one block
print(budget_ms, budget_ms / compute_ms)            # 320.0 ms, 16x real-time margin
# teacher: 120 calls, student: 2 calls, 60x fewer
print(40 * 3, 2, 40 * 3 // 2)
```

The printed mask is a block lower-triangular matrix: tokens within the same block see each other, and every block sees the reference block and earlier blocks but not future ones.

## 0. Roadmap

<div class="tldr">
Muse's real-time avatar is <b>not</b> the traditional "TTS → audio features → 3D face / skeletal animation → rendering" pipeline. It is an <b>audio-driven Diffusion Transformer that generates frames directly in the video VAE latent space</b>. It has three key design choices:
<ol>
<li><b>It consumes speech tokens, not waveforms</b>: the discrete tokens the speech model outputs (the blog calls them VQs) go to both the audio decoder and the video model, so the two are synchronized by construction, and the latency of an audio encoder such as wav2vec / Whisper is gone <a href="#ref-1">[1]</a>.</li>
<li><b>Bidirectional teacher → causal student distillation</b>: Self-Forcing + DMD compress a bidirectional model with 40 steps and three-branch CFG (120 forward passes per block) into a block-causal autoregressive model with 2 steps and no guidance, a fixed-length KV cache, and streaming generation of 8 frames per block <a href="#ref-1">[1]</a>.</li>
<li><b>Heavy inference engineering</b>: 4-bit quantization-aware training, CUDA Graph, fused kernels, a persistent KV cache and dynamic batching let one GB200 serve 12 concurrent sessions at 25 fps <a href="#ref-1">[1]</a>.</li>
</ol></div>

| Section | Content | Key points |
| --- | --- | --- |
| 1 | Notation | Latent shapes, condition symbols |
| 2 | Product level: inputs and outputs | Reference image + speech tokens + rolling window → 448×768, 25 fps |
| 3 | End-to-end system pipeline | One speech token stream drives both voice and video |
| 4 | The network architecture, module by module | Video VAE, patchify, speech branch, block-causal DiT, 2-step sampling |
| 5 | Tensor shapes at a glance | 2688 tokens per block, about 12k tokens of KV |
| 6 | Causal blocks, KV cache and memory-aware positional encodings | Reference anchor + latest W blocks; position remapping |
| 7 | Training pipeline and losses | 40-step teacher → Self-Forcing + DMD → 2-step student → 4-bit QAT |
| 8 | How it reaches 25 fps | 20 ms per block; quantization, CUDA Graph, dynamic batching |
| 9 | End-to-end latency analysis | Streaming through the whole chain; most of the 870 ms is spent on the conversation side |
| 10 | Lip sync, expressions and body | No explicit 3D intermediate representation |
| 11 | Training data | Not mentioned in the blog; all inferred |
| 12 | Results and evaluation | 78% : 22% against Runway, 88% : 12% against HeyGen |
| 13 | Related work | CausVid, Self-Forcing, DMD and Meta's related work |
| 14–16 | Summary, self-check, key takeaways |  |

## 1. Notation

The shapes are estimated for a video VAE with "4× in time, 8× in space, 16 channels", and are all inferred.

| Symbol | Meaning | Shape |
| --- | --- | --- |
| $$x_0$$ | Clean video latent of one block (8 frames) | `16×2×96×56` |
| $$t$$, $$\epsilon$$ | Diffusion time ($$t=0$$ is data, $$t=1$$ is noise), Gaussian noise | `scalar, same as x₀` |
| $$x_t = (1-t)\,x_0 + t\,\epsilon$$ | Noised latent | `same as x₀` |
| $$v$$ | Velocity prediction, with target $$\epsilon - x_0$$ | `same as x₀` |
| $$r$$, $$a$$, $$h$$ | Reference media, speech tokens, history latent window |  |
| $$s_r$$, $$s_a$$ | Strengths of the reference image and speech in multi-condition CFG | `scalar` |
| $$G_\theta$$, $$z$$ | The 2-step student generator and its input noise, $$x = G_\theta(z)$$ | `same as x₀` |
| $$s_{\text{real}}$$, $$s_{\text{fake}}$$, $$\lambda_t$$ | Scores from the teacher (with CFG) and from the fake score network; the weight of the DMD gradient |  |
| $$d$$, $$L$$ | Width and number of layers of the DiT | `scalar` |
| $$W$$ | Number of history blocks kept in the KV cache (not the image width) | `scalar` |
| $$n_q$$, $$M$$ | Number of codebooks of the speech tokens, number of look-ahead tokens | `scalar` |

How this maps to [the real-time video diffusion post, Section 2](/deep-learning/en/fast-video-diffusion/#2-notation): there the student's output is written $$x$$ and noising is written $$x_t = \alpha_t x + \sigma_t\epsilon$$; this post uses the straight path $$\alpha_t = 1-t$$, $$\sigma_t = t$$, so the two agree.

## 2. Product level: inputs and outputs

### Inputs

- <span class="tag b">Blog</span> One piece of **reference media**: a portrait, a full-body illustration, an animal, or even an object.
- <span class="tag b">Blog</span> The **speech token stream** (VQs) from Muse Realtime Voice, carrying both "what is said" (content) and "how it is said" (delivery: tone and prosody).
- <span class="tag b">Blog</span> A **rolling window** of the most recent video latent frames, as motion context.
- <span class="tag i">Inferred (high)</span> Further upstream: user speech → endpoint detection / speech understanding → Muse large model (the Spark family) generates the reply → Realtime Voice generates speech tokens. The blog does not say whether Voice is an end-to-end speech LLM or a "text LLM + TTS" cascade. The product announcement and press coverage mention support for interruption (barge-in) and over a hundred voices [[2]](#ref-2)[[19]](#ref-19).

### Outputs

- <span class="tag b">Blog</span> 448×768 portrait video at 25 fps, synchronized with the speech [[1]](#ref-1).
- <span class="tag b">Blog</span> Portraits show subtle expressions; full-body illustrations show gestures and changes of body pose; appearance stays consistent across multiple turns.
- <span class="tag b">Blog</span> From the moment the user stops speaking to the first synchronized audio-video byte of the reply takes about **870 ms**.
- <span class="tag b">Blog</span> The video carries an invisible Meta Video Seal watermark, which adds no latency.

## 3. End-to-end system pipeline

<figure>
<svg viewBox="0 0 1040 335" role="img" aria-label="Muse real-time conversation system pipeline">
 <text class="sm" x="520" y="16" text-anchor="middle">⟵ about 870 ms: user stops speaking → first synchronized A/V byte ⟶</text>
 <line x1="10" y1="24" x2="1030" y2="24" stroke="var(--line)"/>
 <rect class="io" x="10" y="40" width="110" height="56" rx="8"/><text class="lbl" x="65" y="64" text-anchor="middle">User speech</text><text class="xs" x="65" y="82" text-anchor="middle">mic stream</text>
 <rect class="box dash" x="150" y="40" width="120" height="56" rx="8"/><text class="lbl" x="210" y="64" text-anchor="middle">Endpoint / ASR</text><text class="xs" x="210" y="82" text-anchor="middle">inferred</text>
 <rect class="box" x="300" y="40" width="120" height="56" rx="8"/><text class="lbl" x="360" y="64" text-anchor="middle">Muse LLM</text><text class="xs" x="360" y="82" text-anchor="middle">Spark family · reply</text>
 <rect class="blue" x="450" y="40" width="140" height="56" rx="8"/><text class="lbl" x="520" y="64" text-anchor="middle">Muse Realtime Voice</text><text class="xs" x="520" y="82" text-anchor="middle">streaming speech</text>
 <rect class="violet" x="620" y="46" width="120" height="44" rx="22"/><text class="lbl" x="680" y="73" text-anchor="middle">Speech VQ tokens</text>
 <rect class="box" x="780" y="40" width="110" height="56" rx="8"/><text class="lbl" x="835" y="64" text-anchor="middle">Audio Decoder</text><text class="xs" x="835" y="82" text-anchor="middle">token → waveform</text>
 <rect class="green" x="920" y="40" width="110" height="250" rx="8"/>
 <text class="lbl" x="975" y="110" text-anchor="middle">A/V sync</text>
 <text class="lbl" x="975" y="140" text-anchor="middle">Video engine</text>
 <text class="lbl" x="975" y="170" text-anchor="middle">Video Seal</text>
 <text class="lbl" x="975" y="200" text-anchor="middle">→ client</text>
 <text class="xs" x="975" y="250" text-anchor="middle">448×768 @ 25 fps</text>
 <text class="xs" x="975" y="266" text-anchor="middle">streaming protocol</text>
 <text class="xs" x="975" y="280" text-anchor="middle">not disclosed</text>
 <rect class="io" x="450" y="200" width="140" height="56" rx="8"/><text class="lbl" x="520" y="224" text-anchor="middle">Reference media</text><text class="xs" x="520" y="242" text-anchor="middle">portrait / art / animal</text>
 <rect class="blue" x="620" y="185" width="160" height="86" rx="8" style="stroke-width:2.2"/>
 <text class="ttl" x="700" y="213" text-anchor="middle">Muse Realtime Avatar</text>
 <text class="sm" x="700" y="233" text-anchor="middle">block-causal DiT</text>
 <text class="sm" x="700" y="251" text-anchor="middle">2 steps · 8 frames per block</text>
 <rect class="box dash" x="800" y="200" width="100" height="56" rx="8"/><text class="lbl" x="850" y="224" text-anchor="middle">VAE decode</text><text class="xs" x="850" y="242" text-anchor="middle">latent → pixels</text>
 <path class="arr" d="M120 68 H148" marker-end="url(#ah)"/>
 <path class="arr" d="M270 68 H298" marker-end="url(#ah)"/>
 <path class="arr" d="M420 68 H448" marker-end="url(#ah)"/>
 <path class="arr v" d="M590 68 H618" marker-end="url(#ah-v)"/>
 <path class="arr v" d="M740 68 H778" marker-end="url(#ah-v)"/>
 <path class="arr" d="M890 68 H918" marker-end="url(#ah)"/>
 <path class="arr v" d="M680 90 V183" marker-end="url(#ah-v)"/>
 <text class="xs" x="688" y="132">Same token stream</text><text class="xs" x="688" y="146">→ in sync by design</text>
 <path class="arr" d="M590 228 H618" marker-end="url(#ah)"/>
 <path class="arr" d="M780 228 H798" marker-end="url(#ah)"/>
 <path class="arr" d="M900 228 H918" marker-end="url(#ah)"/>
 <path class="arr w" d="M745 271 V305 H655 V273" marker-end="url(#ah-w)"/>
 <text class="sm" x="700" y="324" text-anchor="middle">latest latent of each block → rolling context for the next</text>
</svg>
<figcaption><b>Figure 1. System pipeline.</b> The speech tokens go both to the audio decoder and to the video model; the video model is conditioned on "speech tokens + reference media + the window of latents it just generated" and produces 8 frames (320 ms) at a time. The blog does not mention endpointing / ASR, VAE decoding or the streaming protocol; these are inferred. For the corresponding original figure, see the streaming architecture diagram in <a href="https://research.meta.ai/blog/bringing-your-muse-to-life">the blog post</a>.</figcaption>
</figure>

### Why speech tokens instead of waveforms (the core design)

Traditional talking-head systems (Hallo, EMO, OmniHuman [[10]](#ref-10), MoCha [[9]](#ref-9), etc.) generally have TTS produce a waveform, extract audio features with wav2vec2 / Whisper, and use them to drive the video. Muse takes the **intermediate discrete tokens** of the TTS directly:

- **Lower latency**: no waiting for waveform decoding and then running an audio encoder; as soon as a token comes out, two branches consume it in parallel.
- **Synchronized by construction**: sound and picture come from the same token sequence with a one-to-one time axis, so there is no A/V drift.
- **A cleaner signal**: tokens already encode phonemes and prosody / emotion, which are directly usable for lip sync and expression intensity and are unaffected by timbre or noise.
- <span class="tag i">Inferred (medium)</span> **It can "look into the future"**: speech tokens are generated much faster than they are played, so when block n of video is generated, the tokens for the next few hundred milliseconds may already exist. People's mouths move **before** the sound (coarticulation), so look-ahead matters for lip sync. The blog does not say whether it is used.
- <span class="tag i">Inferred (medium)</span> The cost: the real audio of every training video has to be encoded with the same speech tokenizer to produce the VQ tokens used as conditions, so the avatar is tied to the voice tokenizer, and changing the speech model means retraining the conditioning branch.

## 4. The network architecture, module by module

<span class="tag b">Blog</span> The blog gives only the following: an audio-driven Diffusion Transformer; conditioned on the speech token stream, the reference media and a rolling window of recent video latents; generation in short causal chunks; a fixed-length KV cache; memory-aware positional encodings; and a bidirectional teacher with 40 steps and three-branch CFG versus a causal student with 2 steps and no guidance [[1]](#ref-1). Below we assemble these into a complete architecture that could be implemented. Every concrete number is an **inference**, mainly modeled on Movie Gen [[7]](#ref-7) / Wan [[8]](#ref-8) (video VAE + DiT), CausVid [[5]](#ref-5) / Self-Forcing [[6]](#ref-6) (causal distillation) and OmniHuman [[10]](#ref-10) / Hallo3 [[11]](#ref-11) (audio conditioning).

<figure>
<svg viewBox="0 0 1040 585" role="img" aria-label="Audio-driven block-causal DiT architecture">
 
  <rect class="io" x="10" y="53" width="120" height="54" rx="8"/><text class="lbl" x="70" y="76" text-anchor="middle">Noisy x_t</text><text class="mono" x="70" y="95" text-anchor="middle">16×2×96×56</text>
 <rect class="box" x="250" y="53" width="150" height="54" rx="8"/><text class="lbl" x="325" y="76" text-anchor="middle">Patchify 2×2 + Linear</text><text class="mono" x="325" y="95" text-anchor="middle">2688 × d · current</text>
 <path class="arr" d="M130 80 H248" marker-end="url(#ah)"/>

 <rect class="grey" x="10" y="124" width="220" height="54" rx="8"/><text class="lbl" x="120" y="147" text-anchor="middle">History latents (generated)</text><text class="xs" x="120" y="166" text-anchor="middle">written via a t=0 pass per block</text>
 <rect class="warm" x="250" y="124" width="150" height="54" rx="8"/><text class="lbl" x="325" y="147" text-anchor="middle">KV cache (fixed)</text><text class="mono" x="325" y="166" text-anchor="middle">ref + latest W blocks</text>
 <path class="arr" d="M230 151 H248" marker-end="url(#ah)"/>

 <rect class="io" x="10" y="200" width="120" height="54" rx="8"/><text class="lbl" x="70" y="223" text-anchor="middle">Reference</text><text class="mono" x="70" y="242" text-anchor="middle">3×768×448</text>
 <rect class="box dash" x="146" y="200" width="88" height="54" rx="8"/><text class="lbl" x="190" y="223" text-anchor="middle">VAE Enc</text><text class="xs" x="190" y="242" text-anchor="middle">shared encoder</text>
 <rect class="warm" x="250" y="200" width="150" height="54" rx="8"/><text class="lbl" x="325" y="223" text-anchor="middle">Reference tokens</text><text class="mono" x="325" y="242" text-anchor="middle">1344 × d · once</text>
 <path class="arr" d="M130 227 H144" marker-end="url(#ah)"/><path class="arr" d="M234 227 H248" marker-end="url(#ah)"/>
 <path class="arr w" d="M325 200 V180" marker-end="url(#ah-w)"/>

 <rect class="violet" x="10" y="277" width="120" height="54" rx="8"/><text class="lbl" x="70" y="300" text-anchor="middle">Speech tokens</text><text class="mono" x="70" y="319" text-anchor="middle">n_q × (8+M) @25Hz</text>
 <rect class="box dash" x="146" y="277" width="254" height="54" rx="8"/><text class="lbl" x="273" y="300" text-anchor="middle">Σ n_q codebook embeddings + Conv</text><text class="mono" x="273" y="319" text-anchor="middle">c_a : (8+M) × d</text>
 <path class="arr v" d="M130 304 H144" marker-end="url(#ah-v)"/>

 <rect class="io" x="10" y="372" width="120" height="54" rx="8"/><text class="lbl" x="70" y="395" text-anchor="middle">Time t</text><text class="xs" x="70" y="414" text-anchor="middle">student: 2 values</text>
 <rect class="box" x="146" y="372" width="254" height="54" rx="8"/><text class="lbl" x="273" y="395" text-anchor="middle">Sinusoidal + MLP</text><text class="xs" x="273" y="414" text-anchor="middle">→ adaLN scale / shift / gate per layer</text>

 
 <rect class="group" x="440" y="30" width="280" height="425" rx="12"/>
 <text class="ttl" x="580" y="50" text-anchor="middle">DiT Block × L</text>
 <rect class="grey dash" x="460" y="62" width="240" height="36" rx="6"/><text class="lbl" x="580" y="85" text-anchor="middle">adaLN-Zero (t)</text>
 <rect class="blue" x="460" y="114" width="240" height="140" rx="8"/>
 <text class="lbl" x="580" y="137" text-anchor="middle">Self-Attention (block-causal)</text>
 <rect class="warm" x="474" y="152" width="44" height="22"/>
 <rect class="grey" x="518" y="152" width="40" height="22" style="stroke:var(--muted)"/><rect class="grey" x="558" y="152" width="40" height="22" style="stroke:var(--muted)"/><rect class="grey" x="598" y="152" width="40" height="22" style="stroke:var(--muted)"/>
 <rect class="blue" x="638" y="152" width="48" height="22" style="fill:var(--accent);opacity:.55"/>
 <text class="xs" x="496" y="188" text-anchor="middle">Ref.</text><text class="xs" x="578" y="188" text-anchor="middle">History (W blocks)</text><text class="xs" x="662" y="188" text-anchor="middle">Current</text>
 <text class="sm" x="580" y="206" text-anchor="middle">Q = current block</text>
 <text class="sm" x="580" y="222" text-anchor="middle">K, V = all visible tokens</text>
 <text class="sm" x="580" y="238" text-anchor="middle">3D RoPE + memory-aware remap</text>
 <rect class="violet dash" x="460" y="280" width="240" height="48" rx="8"/><text class="lbl" x="580" y="300" text-anchor="middle">Cross-Attn → speech</text><text class="xs" x="580" y="318" text-anchor="middle">time-aligned local window</text>
 <rect class="grey dash" x="460" y="345" width="240" height="34" rx="6"/><text class="lbl" x="580" y="367" text-anchor="middle">adaLN-Zero (t)</text>
 <rect class="box" x="460" y="395" width="240" height="40" rx="6"/><text class="lbl" x="580" y="420" text-anchor="middle">FFN (SwiGLU)</text>
 <path class="arr" d="M580 98 V112" marker-end="url(#ah)"/>
 <path class="arr" d="M580 254 V278" marker-end="url(#ah)"/>
 <path class="arr" d="M580 328 V343" marker-end="url(#ah)"/>
 <path class="arr" d="M580 379 V393" marker-end="url(#ah)"/>
 
 <path class="arr a" d="M400 80 H458" marker-end="url(#ah-a)"/>
 <path class="arr w" d="M400 151 H458" marker-end="url(#ah-w)"/>
 <path class="arr v" d="M400 304 H458" marker-end="url(#ah-v)"/>
 <path class="arr" d="M400 399 H422 V362 H458" marker-end="url(#ah)"/>

 
 <rect class="box" x="460" y="480" width="240" height="50" rx="8"/><text class="lbl" x="580" y="501" text-anchor="middle">Final adaLN + Linear + Unpatchify</text><text class="mono" x="580" y="520" text-anchor="middle">v̂ or x̂₀ : 16×2×96×56</text>
 <path class="arr" d="M580 435 V478" marker-end="url(#ah)"/>

 
 <rect class="green" x="770" y="60" width="250" height="118" rx="8"/>
 <text class="ttl" x="895" y="84" text-anchor="middle">2-step sampler (student)</text>
 <text class="sm" x="895" y="106" text-anchor="middle">t₁ = 1 → predict x̂₀ → re-noise to t₂</text>
 <text class="sm" x="895" y="124" text-anchor="middle">t₂ → predict x̂₀ = final latent</text>
 <text class="sm" x="895" y="142" text-anchor="middle">No CFG (distilled into the weights)</text>
 <text class="xs" x="895" y="162" text-anchor="middle">Teacher: 40 steps × 3 CFG branches</text>
 <path class="arr" d="M700 505 H740 V119 H768" marker-end="url(#ah)"/>
 <path class="arr g dash" d="M895 60 V8 H70 V51" marker-end="url(#ah-g)"/>
 <text class="xs" x="903" y="32">Step 2: re-noise, rerun</text>
 <rect class="blue" x="770" y="205" width="250" height="54" rx="8"/><text class="lbl" x="895" y="228" text-anchor="middle">Clean latent of block n</text><text class="mono" x="895" y="247" text-anchor="middle">16×2×96×56 (= 8 frames)</text>
 <path class="arr" d="M895 178 V203" marker-end="url(#ah)"/>
 <rect class="box dash" x="770" y="290" width="250" height="54" rx="8"/><text class="lbl" x="895" y="313" text-anchor="middle">Causal VAE decode (cached)</text><text class="mono" x="895" y="332" text-anchor="middle">→ 8 × 3 × 768 × 448</text>
 <path class="arr" d="M895 259 V288" marker-end="url(#ah)"/>
 <rect class="io" x="770" y="375" width="250" height="54" rx="8"/><text class="lbl" x="895" y="398" text-anchor="middle">8 RGB frames = 320 ms playback</text><text class="xs" x="895" y="417" text-anchor="middle">→ watermark → video engine</text>
 <path class="arr" d="M895 344 V373" marker-end="url(#ah)"/>
 <text class="sm" x="895" y="458" text-anchor="middle">This latent is also written back to</text>
 <text class="sm" x="895" y="475" text-anchor="middle">the KV cache as history for block n+1</text>

 
 <rect class="box" x="10" y="470" width="28" height="16" rx="3"/><text class="xs" x="46" y="482">Stated in blog / necessarily present</text>
 <rect class="box dash" x="10" y="496" width="28" height="16" rx="3"/><text class="xs" x="46" y="508">Exact form inferred</text>
 <text class="xs" x="10" y="540">d ≈ 2048–3072, L ≈ 28–40, M = number of look-ahead speech tokens</text>
 <text class="xs" x="10" y="558">Shapes estimated for a 4× temporal / 8× spatial / 16-channel VAE</text>
 <text class="xs" x="10" y="576">(all inferred)</text>
</svg>
<figcaption><b>Figure 2. Inferred architecture of Muse Realtime Avatar (one denoising pass over one 8-frame block).</b> The noisy latent of the current block is cut into tokens and passes through L DiT blocks: block-causal self-attention looks at "reference tokens + history window + current block", cross-attention looks at the time-aligned speech features, and the diffusion time modulates the layers through adaLN. After 2 sampling steps we get a clean latent, which is decoded into 8 frames and also written back to the KV cache for the next block.</figcaption>
</figure>

### 4.1 Video VAE: compressing pixels into latents

<span class="tag i">Inferred (high)</span> Producing a frame every 2.5 ms is only possible if the DiT does not run on pixels. Almost certainly the model uses a **spatiotemporally compressing causal video VAE** (like Movie Gen's TAE [[7]](#ref-7) or Wan's causal 3D VAE [[8]](#ref-8)). With the most common configuration of "4× in time, 8× in space, 16 channels":

- A 448×768 frame becomes a 56×96 latent (width × height) with 16 channels.
- With 4× temporal compression, 8 pixel frames correspond to 2 latent frames, so the latent of one block is `16×2×96×56`. A causal VAE usually encodes the first frame as a latent frame on its own and then one latent frame per 4 frames (the input length is 1+4k frames), so what we describe here is the steady state of streaming generation; how the first block is aligned, the blog does not say.
- The decoder must be **causal and have a temporal cache** (decoding block by block, as in CausVid); otherwise jumps appear at block boundaries.

### 4.2 Tokenizer: patchify and reference tokens

- **Current block**: 2×2 spatial patches (1 in time) + a linear projection, giving 48×28 = **1344 tokens** per latent frame and **2688 tokens** per block.
- **Reference image** <span class="tag i">Inferred (medium)</span>: encoded into a single latent frame by the same VAE, then patchified into 1344 tokens. Its K/V are computed once at the start of the session and placed at the front of the cache, so every later block can attend to them, like an "identity anchor / attention sink" [[14]](#ref-14). The "consistent appearance across turns" the blog mentions probably relies mainly on this. This approach suits causal streaming better than concatenating the reference along the channel dimension (the early Hallo approach), because the reference does not cost any computation per block.
- That full-body illustrations, animals and objects also work as references suggests the reference branch does not depend on face detection or keypoints and relies purely on latents.

<a id="43-speech-branch"></a>
### 4.3 The speech conditioning branch

<span class="tag i">Inferred (medium)</span> Everything in this section is inferred.

- **Input**: speech VQ tokens. With an RVQ / multi-codebook structure (Mimi- or EnCodec-like), each time step has $$n_q$$ codebook indices; the most natural frame rate is **12.5 Hz or 25 Hz**. At 25 Hz it lines up exactly with 25 fps video, so a block of 8 frames corresponds to 8 time steps.
- **Encoding**: one embedding table per codebook, with the $$n_q$$ embeddings summed into one vector per time step; then a small temporal convolution or Transformer aggregates local context and outputs `c_a: (8+M) × d`. $$M$$ is the possible look-ahead (for example looking 4–8 tokens ahead, 160–320 ms).
- **Injection**: two mainstream options. ① **Cross-attention**: video tokens are Q and speech features are K/V, with a time-aligned local mask (used by OmniHuman [[10]](#ref-10) and Hallo3 [[11]](#ref-11)); ② **Per-time addition**: align the speech features to the latent frames and then modulate with adaLN or add them directly to the tokens of the corresponding frame. Figure 2 draws ①, because it is more flexible for look-ahead.
- The blog stresses that the tokens carry both content and delivery, so this single branch drives both the **lip shapes** (content) and the **expression intensity / head motion** (delivery), with no separate emotion encoder.

### 4.4 The DiT block

<span class="tag i">Inferred (medium)</span> A standard video DiT block (the same structure as Movie Gen and Wan). Each layer does the following in order:

1. **adaLN-Zero**: the embedding of the diffusion time t produces scale / shift / gate that modulate the LayerNorm. The student has only two time values, so this part can be precomputed.
2. **Block-causal self-attention** <span class="tag b">Blog: causal + fixed-length KV cache</span>: Q comes only from the 2688 tokens of the current block; K/V come from "reference 1344 + latest W blocks × 2688 + current block 2688". Attention is bidirectional within a block and sees only the past across blocks. The positional encoding is 3D RoPE (time × height × width), with the time axis remapped; see [Section 6](#6-causal-blocks-kv-cache).
3. **Cross-attention** to the speech features (see [Section 4.3](#43-speech-branch)).
4. **FFN** (SwiGLU), with a residual connection.

**Size estimate** <span class="tag i">Inferred (low)</span>: with 20 ms per block for a single session and 12 sessions on one GB200, working backward from FP4 compute puts the model at roughly **2–5B parameters** ($$d$$ ≈ 2048–3072, $$L$$ ≈ 28–40 layers). A larger model would not fit the 12-session budget even with 2 steps and FP4.

### 4.5 Output head and sampling

- A final adaLN + linear layer + unpatchify returns to `16×2×96×56`. The prediction target is the flow-matching velocity v (Movie Gen uses flow matching [[7]](#ref-7)), or x̂₀, which is common after DMD distillation.
- <span class="tag b">Blog</span> The student takes 2 steps with no guidance: step 1 predicts x̂₀ from pure noise (t=1) and re-noises to t₂; step 2 predicts x̂₀ again as the final result.
- <span class="tag i">Inferred (medium)</span> CausVid / Self-Forcing, after generating a block, run one more forward pass with the clean latent at t=0 to **write the KV cache** [[5]](#ref-5)[[6]](#ref-6), so the next block sees K/V of a clean history. So each block may actually be "2 denoising passes + 1 cache write". The blog's "20 ms per block" may already include all of them.

## 5. Tensor shapes at a glance

<span class="tag i">Inferred</span> All shapes in the table below are estimated under the assumptions of Section 4.

| Module | Input | Output | Notes |
| --- | --- | --- | --- |
| Reference VAE encoding | `3×768×448` | `16×1×96×56` | Once at session start |
| Reference patchify | `16×1×96×56` | `1344×d` | K/V stay in the cache |
| Current-block patchify | `16×2×96×56` | `2688×d` | 8 frames = 2 latent frames |
| Speech branch | `n_q×(8+M) indices` | `(8+M)×d` | 25 Hz assumed |
| Time embedding | `t (scalar)` | `6d (per layer)` | adaLN parameters |
| Self-Attn | `Q 2688; KV 1344+2688(W+1)` | `2688×d` | KV ≈ 12k tokens when W=3 |
| Cross-Attn | `Q 2688; KV (8+M)` | `2688×d` | Aligned per frame |
| Output head | `2688×d` | `16×2×96×56` | v̂ or x̂₀ |
| VAE decoding | `16×2×96×56` | `8×3×768×448` | Causal, with cache |

<a id="6-causal-blocks-kv-cache"></a>
## 6. Causal blocks, KV cache and memory-aware positional encodings

<figure>
<svg viewBox="0 0 1040 296" role="img" aria-label="KV cache rolling window and attention mask">
 <text class="ttl" x="20" y="24">(a) Rolling window (example: W = 3)</text>
 <path d="M270 70 V60 H544 V70" fill="none" stroke="var(--accent)" stroke-width="1.4"/>
 <text class="sm" x="407" y="56" text-anchor="middle" style="fill:var(--accent)">Visible to the current block: history + itself</text>
 <rect class="warm" x="20" y="80" width="64" height="46" rx="6"/><text class="lbl" x="52" y="108" text-anchor="middle">Ref.</text>
 <text class="lbl" x="107" y="108" text-anchor="middle">…</text>
 <rect class="grey" x="130" y="80" width="64" height="46" rx="6" opacity=".55"/><text class="lbl" x="162" y="108" text-anchor="middle" style="fill:var(--muted)">n−5</text>
 <rect class="grey" x="200" y="80" width="64" height="46" rx="6" opacity=".55"/><text class="lbl" x="232" y="108" text-anchor="middle" style="fill:var(--muted)">n−4</text>
 <rect class="violet" x="270" y="80" width="64" height="46" rx="6"/><text class="lbl" x="302" y="108" text-anchor="middle">n−3</text>
 <rect class="violet" x="340" y="80" width="64" height="46" rx="6"/><text class="lbl" x="372" y="108" text-anchor="middle">n−2</text>
 <rect class="violet" x="410" y="80" width="64" height="46" rx="6"/><text class="lbl" x="442" y="108" text-anchor="middle">n−1</text>
 <rect class="blue" x="480" y="80" width="64" height="46" rx="6" style="stroke-width:2.2"/><text class="lbl" x="512" y="108" text-anchor="middle">n</text>
 <rect class="box dash" x="550" y="80" width="64" height="46" rx="6" opacity=".6"/><text class="lbl" x="582" y="108" text-anchor="middle" style="fill:var(--muted)">n+1</text>
 <path class="arr w" d="M52 80 C60 14 470 14 505 78" marker-end="url(#ah-w)"/>
 <text class="xs" x="197" y="146" text-anchor="middle">Evicted from memory</text>
 <text class="xs" x="582" y="146" text-anchor="middle">Not generated yet</text>
 <text class="sm" x="20" y="182">Original time position</text>
 <text class="mono" x="52" y="200" text-anchor="middle">fixed</text><text class="mono" x="302" y="200" text-anchor="middle">2n−6</text><text class="mono" x="372" y="200" text-anchor="middle">2n−4</text><text class="mono" x="442" y="200" text-anchor="middle">2n−2</text><text class="mono" x="512" y="200" text-anchor="middle">2n</text>
 <text class="sm" x="20" y="232">After remapping</text>
 <text class="mono" x="52" y="250" text-anchor="middle">fixed</text><text class="mono" x="302" y="250" text-anchor="middle" style="fill:var(--accent)">0</text><text class="mono" x="372" y="250" text-anchor="middle" style="fill:var(--accent)">2</text><text class="mono" x="442" y="250" text-anchor="middle" style="fill:var(--accent)">4</text><text class="mono" x="512" y="250" text-anchor="middle" style="fill:var(--accent)">6</text>
 <text class="xs" x="20" y="278">Raw positions grow without bound; after remapping, in-window positions stay in the range seen in training (inferred)</text>

 <text class="ttl" x="700" y="24">(b) Student attention mask</text>
 <g transform="translate(760,50)">
  <text class="xs" x="20" y="-6" text-anchor="middle">R</text><text class="xs" x="60" y="-6" text-anchor="middle">c₁</text><text class="xs" x="100" y="-6" text-anchor="middle">c₂</text><text class="xs" x="140" y="-6" text-anchor="middle">c₃</text><text class="xs" x="180" y="-6" text-anchor="middle">n</text>
  <text class="xs" x="-10" y="25" text-anchor="end">R</text><text class="xs" x="-10" y="65" text-anchor="end">c₁</text><text class="xs" x="-10" y="105" text-anchor="end">c₂</text><text class="xs" x="-10" y="145" text-anchor="end">c₃</text><text class="xs" x="-10" y="185" text-anchor="end">n</text>
  <g stroke="var(--line)" fill="none"><rect x="0" y="0" width="200" height="200"/></g>
  <g class="cells">
   <rect class="warm" x="0" y="0" width="40" height="40"/>
   <rect class="warm" x="0" y="40" width="40" height="40"/><rect class="violet" x="40" y="40" width="40" height="40"/>
   <rect class="warm" x="0" y="80" width="40" height="40"/><rect class="violet" x="40" y="80" width="40" height="40"/><rect class="violet" x="80" y="80" width="40" height="40"/>
   <rect class="warm" x="0" y="120" width="40" height="40"/><rect class="violet" x="40" y="120" width="40" height="40"/><rect class="violet" x="80" y="120" width="40" height="40"/><rect class="violet" x="120" y="120" width="40" height="40"/>
   <rect class="warm" x="0" y="160" width="40" height="40"/><rect class="violet" x="40" y="160" width="40" height="40"/><rect class="violet" x="80" y="160" width="40" height="40"/><rect class="violet" x="120" y="160" width="40" height="40"/><rect class="blue" x="160" y="160" width="40" height="40"/>
  </g>
  <text class="xs" x="100" y="218" text-anchor="middle">Row = query block, column = key block; bidirectional within a block</text>
 </g>
 <text class="xs" x="860" y="287" text-anchor="middle">The teacher is fully bidirectional (full matrix)</text>
</svg>
<figcaption><b>Figure 3. Bounded context.</b> (a) Reference tokens are always kept, only the latest W blocks of history are kept, and earlier ones are evicted, so compute and memory do not grow with conversation length <span class="tag b">Blog</span>. The time positions are remapped so that in-window positions stay within the training distribution <span class="tag i">Inferred (medium)</span>. (b) The block-causal mask: each block can see only the reference and the past, whereas the teacher is bidirectional over the whole sequence.</figcaption>
</figure>

- <span class="tag b">Blog</span> 8 frames per block, with the latest latent of each block serving as the condition for the next; a fixed-length KV cache; memory-aware positional encodings [[1]](#ref-1).
- <span class="tag i">Inferred (medium)</span> The most likely meaning of "memory-aware": the RoPE time index is not the global frame number but a position relative to the window, with the reference tokens at a fixed special position. Otherwise, after 10 minutes the position indices would far exceed the training length and the picture would collapse. The attention sink + position rearrangement of StreamingLLM [[14]](#ref-14) is the same idea; AvatarForcing [[15]](#ref-15) also re-indexes the RoPE position of the reference frame to a fixed position relative to the current window.
- <span class="tag i">Inferred</span> Block size is a trade-off between latency and quality: smaller blocks mean a faster first frame and more responsiveness, but the fixed per-block overhead (attention over the reference and the window) takes a larger share and temporal coherence is harder. Under the assumptions of Section 4.1, 8 frames correspond to 2 latent frames, already close to the smallest sensible unit <span class="tag i">Inferred (low)</span>.

## 7. Training pipeline and losses

<figure>
<svg viewBox="0 0 1040 200" role="img" aria-label="Training stages">
 <g>
  <rect class="box dash" x="10" y="20" width="180" height="150" rx="10"/>
  <text class="ttl" x="100" y="48" text-anchor="middle">① Video base model</text>
  <text class="sm" x="100" y="78" text-anchor="middle">General image-to-video DiT</text>
  <text class="sm" x="100" y="100" text-anchor="middle">Massive video + images</text>
  <text class="sm" x="100" y="122" text-anchor="middle">Possibly Movie Gen-based</text>
  <text class="xs" x="100" y="156" text-anchor="middle" style="fill:var(--infer)">Inferred (high)</text>
 </g>
 <g>
  <rect class="blue" x="218" y="20" width="180" height="150" rx="10"/>
  <text class="ttl" x="308" y="48" text-anchor="middle">② Audio-driven teacher</text>
  <text class="sm" x="308" y="78" text-anchor="middle">Bidirectional attention</text>
  <text class="sm" x="308" y="100" text-anchor="middle">Cond.: VQ, ref, context</text>
  <text class="sm" x="308" y="122" text-anchor="middle">40 steps · 3-branch CFG</text>
  <text class="xs" x="308" y="156" text-anchor="middle" style="fill:var(--blog)">Blog</text>
 </g>
 <g>
  <rect class="box dash" x="426" y="20" width="180" height="150" rx="10"/>
  <text class="ttl" x="516" y="48" text-anchor="middle">③ Causal init</text>
  <text class="sm" x="516" y="78" text-anchor="middle">Switch to block-causal mask</text>
  <text class="sm" x="516" y="100" text-anchor="middle">Regress teacher ODE paths</text>
  <text class="sm" x="516" y="122" text-anchor="middle">(as in CausVid)</text>
  <text class="xs" x="516" y="156" text-anchor="middle" style="fill:var(--infer)">Inferred (medium)</text>
 </g>
 <g>
  <rect class="green" x="634" y="20" width="180" height="150" rx="10" style="stroke-width:2.2"/>
  <text class="ttl" x="724" y="48" text-anchor="middle">④ Self-Forcing + DMD</text>
  <text class="sm" x="724" y="78" text-anchor="middle">Roll out on its own history</text>
  <text class="sm" x="724" y="100" text-anchor="middle">Match teacher (with CFG)</text>
  <text class="sm" x="724" y="122" text-anchor="middle">→ 2 steps, no guidance</text>
  <text class="xs" x="724" y="156" text-anchor="middle" style="fill:var(--blog)">Blog</text>
 </g>
 <g>
  <rect class="warm" x="842" y="20" width="188" height="150" rx="10"/>
  <text class="ttl" x="936" y="48" text-anchor="middle">⑤ 4-bit QAT</text>
  <text class="sm" x="936" y="78" text-anchor="middle">Quantization-aware tuning</text>
  <text class="sm" x="936" y="100" text-anchor="middle">FP4 inference (GB200)</text>
  <text class="sm" x="936" y="122" text-anchor="middle">+ CUDA Graph / fused kernels</text>
  <text class="xs" x="936" y="156" text-anchor="middle" style="fill:var(--blog)">Blog</text>
 </g>
 <path class="arr" d="M190 95 H216" marker-end="url(#ah)"/><path class="arr" d="M398 95 H424" marker-end="url(#ah)"/><path class="arr" d="M606 95 H632" marker-end="url(#ah)"/><path class="arr" d="M814 95 H840" marker-end="url(#ah)"/>
 <text class="xs" x="516" y="192" text-anchor="middle">Quality comes from the teacher (②); speed comes from distillation (③④) and quantization (⑤)</text>
</svg>
<figcaption><b>Figure 4. Inferred training stages.</b> The blog explicitly mentions ②④⑤; ① and ③ are filled in following the standard pipeline of the CausVid <a href="#ref-5">[5]</a> / Self-Forcing <a href="#ref-6">[6]</a> papers.</figcaption>
</figure>

### 7.1 The teacher: flow matching and three-branch CFG

<span class="tag i">Inferred (medium)</span> The training objective is most likely flow matching (the same as Movie Gen [[7]](#ref-7)). The condition $$c=(r,a,h)$$ consists of the reference, the speech and the history:

$$x_t=(1-t)\,x_0+t\,\epsilon,\qquad \mathcal L_{\text{FM}}=\mathbb E_{t,x_0,\epsilon}\big\|v_\theta(x_t,t,c)-(\epsilon-x_0)\big\|^2$$

During training the reference and speech conditions are randomly dropped; at inference the <span class="tag b">Blog</span> uses "three-branch CFG, 3 forward passes per step". The most likely decomposition is [Eq. (2)](/deep-learning/en/fast-video-diffusion/#eq-2) in [the real-time video diffusion post, Section 3.2](/deep-learning/en/fast-video-diffusion/#32-multi-condition-cfg) (consistent with the multi-condition CFG of OmniHuman [[10]](#ref-10) and Hallo3 [[11]](#ref-11)): the three calls are unconditional, reference image only, and reference image plus speech; $$s_r$$ controls how strongly identity is preserved, and $$s_a$$ controls how strongly lip shapes / expressions follow the speech. 40 steps × 3 = 120 forward passes per block, exactly the 120 NFE the blog mentions [[1]](#ref-1).

### 7.2 The student: Self-Forcing + DMD

<span class="tag b">Blog</span> The student is distilled from the teacher through self-forcing and distribution matching distillation [[1]](#ref-1). The two techniques are derived in [the real-time video diffusion post, Section 4 (DMD)](/deep-learning/en/fast-video-diffusion/#4-dmd-distribution-matching-distillation) and [Section 7 (Self-Forcing)](/deep-learning/en/fast-video-diffusion/#7-self-forcing-train-the-way-inference-runs); here we only summarize. DMD [[3]](#ref-3) does not make the student regress the teacher's trajectory; instead it makes the student's output **distribution** match the teacher's: after a student sample $$x = G_\theta(z)$$ is noised into $$x_t$$, the gradient is $$\mathbb E\big[\lambda_t\,(s_{\text{fake}}(x_t,t)-s_{\text{real}}(x_t,t))^{\top}\,\partial x_t/\partial\theta\big]$$, where $$s_{\text{real}}$$ comes from the frozen teacher (with three-branch CFG) and $$s_{\text{fake}}$$ comes from a fake score network fitted online to the student's distribution. CFG sits only on the teacher side, so what the student learns is the "distribution with guidance", and no CFG is needed at inference; this corresponds to the jointly distilled CFG the blog mentions. Self-Forcing [[6]](#ref-6) makes the student generate block by block during training, just as at inference, so the context of block n is the blocks the student itself generated earlier, and the DMD loss is computed over the whole rollout; this corresponds to the blog's "training on the student's own generated context to resist drift".

The Muse-specific numbers [[1]](#ref-1): the teacher uses bidirectional attention, 40 steps and 3 forward passes per step (120 per block); the student uses block-causal attention with a fixed-length KV cache, 2 steps and no CFG (2 per block), a 60× reduction in network calls. In human preference the student slightly beats the teacher, 55% : 45%, consistent with what the DMD papers observe: distribution matching removes the oversaturation that high CFG causes, and the picture looks more natural.

<span class="tag i">Inferred (medium)</span> The reverse KL favors locking onto high-density modes, which for avatars may show up as smaller motion amplitude. DynaForcing [[18]](#ref-18) calls the tendency of the student to become static when distilling avatars with Self-Forcing + DMD "dynamic collapse", and mitigates it with rollouts anchored to real dynamics, motion rewards and similar means. The blog does not say whether Muse ran into this problem or how it was handled.

## 8. How it reaches 25 fps

- 25 fps → a 40 ms budget per frame; 8 frames per block correspond to 320 ms of playback.
- <span class="tag b">Blog</span> A single session on a GB200 takes 20 ms per block, or 2.5 ms per frame; throughput is 8× that of a "2-step BF16 baseline", and one GB200 runs 12 real-time sessions [[1]](#ref-1).
- <span class="tag i">Inferred</span> 20–40 ms for a single session against 320 ms of playback is roughly an 8–16× real-time margin, and that margin is what gets spent on running many sessions concurrently.

### 8.1 Systems and kernel engineering

<span class="tag b">Blog</span> The blog lists the optimizations below; the specific details are <span class="tag i">Inferred</span>. For the general principles, see [the real-time video diffusion post, Section 8](/deep-learning/en/fast-video-diffusion/#8-inference-acceleration-4-bit-quantization-cuda-graph-and-fused-kernels).

- **4-bit QAT**: the GB200 is Blackwell, with native FP4 (NVFP4) tensor cores; QAT keeps image quality at 4 bits, and probably accounts for the bulk of the 8× throughput.
- **Persistent KV cache**: kept in GPU memory for the whole session; **cache-aware routing** pins the requests of a session to the GPU that holds its cache.
- **Latency-aware dynamic batching**: blocks from many sessions are batched together while making sure no session misses its real-time deadline.
- **Fused kernels + CUDA Graph**: with 2 steps and a small batch, inference would be dominated by kernel launch overhead; CUDA Graph records the whole forward pass as a graph and submits it in one go.
- Joint optimization with NVIDIA; an in-house real-time video engine; end-to-end audio-video orchestration.

<a id="82-870-ms-breakdown"></a>
### 8.2 A rough breakdown of the 870 ms

<span class="tag i">Inferred (low)</span> The blog gives only the total; every row below is an estimate.

| Stage | Estimate |
| --- | --- |
| Endpoint detection (deciding the user has finished) | 100–300 ms |
| LLM first token + first batch of Voice speech tokens | 200–400 ms |
| Avatar first block (2 forward passes + VAE decoding) | 30–60 ms |
| Watermark, encoding, network | 50–150 ms |

Video generation takes only a small part, and the bottleneck is on the conversation side. This also shows that distilling to 2 steps is enough, with no need to push for 1 step.

## 9. End-to-end latency analysis

Muse's low latency does not come from one model being especially fast, but from **the whole chain being streaming from start to finish**: each stage starts working as soon as it has a little input, without waiting for the previous stage to finish a whole sentence. The video model is the cheapest link in this chain. This section analyzes five aspects: streaming granularity, latency allocation, an always-on video stream, look-ahead, and compute.

### 9.1 Token-level streaming, not sentence-by-sentence

<span class="tag b">Blog</span> The blog describes the three components as forming "a single streaming system", with Realtime Voice "producing a stream of speech tokens" and the audio decoder and the Avatar model "consuming the same stream" [[1]](#ref-1). So there is no step where "the speech model generates a whole sentence and then hands it to the video model".

- The Avatar needs 8 frames per block, that is, the tokens for 320 ms of speech. As soon as Voice has emitted the tokens for those 320 ms, the first block of video can start computing, without waiting for the whole sentence.
- Speech tokens are generated much faster than they are played (speech models typically run several to over ten times faster than real time), so "collecting 320 ms of tokens" itself takes only a few tens of milliseconds.
- The Avatar takes 20 ms per block <span class="tag b">Blog</span>; with VAE decoding, the first block of video can come out within a few tens of milliseconds of receiving the tokens, finishing at about the same time as audio decoding.

So adding the avatar picture costs only a few tens to roughly a hundred milliseconds over a voice-only conversation <span class="tag i">Inferred (medium)</span>.

<figure>
<svg viewBox="0 0 1040 360" role="img" aria-label="Streaming timeline of one reply">
 <text class="sm" x="537" y="18" text-anchor="middle">⟵ about 870 ms (blog): user stops → first A/V byte ⟶</text>
 <path d="M320 26 V32 H755 V26" fill="none" stroke="var(--fg)" stroke-width="1.2"/>
 <line x1="320" y1="36" x2="320" y2="322" stroke="var(--muted)" stroke-dasharray="4 4"/>
 <line x1="755" y1="36" x2="755" y2="322" stroke="var(--green)" stroke-dasharray="4 4"/>
 <text class="lbl" x="10" y="62">User speaking</text>
 <rect class="io" x="120" y="47" width="200" height="22" rx="4"/><text class="xs" x="220" y="62" text-anchor="middle">…last sentence</text>
 <text class="lbl" x="10" y="96">Endpointing</text>
 <rect class="box dash" x="320" y="81" width="100" height="22" rx="4"/><text class="xs" x="370" y="96" text-anchor="middle">end of speech</text>
 <text class="lbl" x="10" y="130">Muse LLM</text>
 <rect class="grey" x="420" y="115" width="125" height="22" rx="4"/><text class="xs" x="482" y="130" text-anchor="middle">first token</text>
 <rect class="grey" x="545" y="115" width="475" height="22" rx="4" opacity=".55"/><text class="xs" x="780" y="130" text-anchor="middle">streams output while thinking</text>
 <text class="lbl" x="10" y="164">Speech tokens</text>
 <rect class="violet" x="545" y="149" width="475" height="22" rx="4"/>
 <g stroke="var(--violet)" stroke-width="1"><line x1="560" y1="152" x2="560" y2="168"/><line x1="575" y1="152" x2="575" y2="168"/><line x1="590" y1="152" x2="590" y2="168"/><line x1="605" y1="152" x2="605" y2="168"/><line x1="620" y1="152" x2="620" y2="168"/><line x1="635" y1="152" x2="635" y2="168"/></g>
 <text class="xs" x="800" y="164" text-anchor="middle">faster than real time; builds up hundreds of ms ahead</text>
 <text class="lbl" x="10" y="198">Avatar DiT</text>
 <rect class="grey" x="120" y="183" width="10" height="22"/><rect class="grey" x="280" y="183" width="10" height="22"/><rect class="grey" x="440" y="183" width="10" height="22"/>
 <text class="xs" x="205" y="223" text-anchor="middle">idle / listening motion continues</text>
 <rect class="blue" x="580" y="183" width="12" height="22"/><rect class="blue" x="740" y="183" width="12" height="22"/><rect class="blue" x="900" y="183" width="12" height="22"/>
 <text class="xs" x="600" y="223">8 frames per block, 20 ms compute</text>
 <text class="lbl" x="10" y="250">Audio decode</text>
 <rect class="box" x="580" y="235" width="12" height="22"/><rect class="box" x="740" y="235" width="12" height="22"/><rect class="box" x="900" y="235" width="12" height="22"/>
 <text class="lbl" x="10" y="284">Encode / net</text>
 <rect class="green dash" x="600" y="269" width="155" height="22" rx="4"/><text class="xs" x="677" y="284" text-anchor="middle">watermark · encode · stream</text>
 <text class="lbl" x="10" y="318">Playback</text>
 <rect class="blue" x="755" y="303" width="160" height="22" rx="4"/><text class="xs" x="835" y="318" text-anchor="middle">block 1 · 320 ms</text>
 <rect class="blue" x="915" y="303" width="105" height="22" rx="4" opacity=".7"/><text class="xs" x="967" y="318" text-anchor="middle">block 2 …</text>
 <g class="mono"><text x="120" y="348" text-anchor="middle">−400</text><text x="320" y="348" text-anchor="middle">0</text><text x="420" y="348" text-anchor="middle">200</text><text x="520" y="348" text-anchor="middle">400</text><text x="620" y="348" text-anchor="middle">600</text><text x="720" y="348" text-anchor="middle">800</text><text x="820" y="348" text-anchor="middle">1000</text><text x="920" y="348" text-anchor="middle">1200</text><text x="1015" y="348" text-anchor="end">ms</text></g>
 <line x1="120" y1="334" x2="1020" y2="334" stroke="var(--line)"/>
</svg>
<figcaption><b>Figure 5. Streaming timeline of one reply (schematic; the durations of each stage are inferred).</b> The horizontal axis is 0 at the moment the user stops speaking. Only the 870 ms total and "8 frames per block, 20 ms compute" come from the blog. The Avatar and audio decoding are just a few thin bars on the timeline; most of the time goes to endpointing, the LLM's first token and the network.</figcaption>
</figure>

### 9.2 Where the 870 ms goes: video hardly takes any time

The table in [Section 8.2](#82-870-ms-breakdown) gave rough estimates: endpoint detection 100–300 ms, LLM first token plus the first speech tokens 200–400 ms, Avatar first block 30–60 ms, watermark, encoding and network 50–150 ms <span class="tag i">Inferred (low)</span>. Video accounts for only about 5%. So end-to-end latency is determined mainly by the conversation side, and the goal on the video side is **not to hold things up**.

Some common ways to speed up the conversation side (general industry practice; Meta has not disclosed which ones Muse uses) <span class="tag i">Inferred (medium)</span>:

- **Predictive endpoint detection**: instead of waiting for 500 ms of silence, use a model to decide from semantics and intonation that "the sentence is finished", and even start generating an answer before the user has finished speaking; use it if the user has finished, and discard it if not.
- **Streaming LLM output**: the LLM generates while downstream consumes; speech synthesis starts as soon as the first short piece of the reply appears, without waiting for the whole answer.
- **The form of the speech model**: if Realtime Voice is an end-to-end speech LLM (generating speech tokens directly from the conversation), the "text → TTS" hop can also be saved. The press coverage only confirms that it can be interrupted at any time and has over a hundred voices, and does not disclose whether it is end-to-end or an LLM + TTS cascade.

### 9.3 An easily overlooked point: the video stream never stops

<span class="tag b">Blog</span> The blog says generation continues "throughout the conversation", with the model generating on indefinitely with a rolling window. <span class="tag i">Inferred (medium)</span> This means that while the user is speaking, the Avatar keeps generating idle and listening frames (blinking, slight sway), so the video stream and the streaming channel are always warm. When it is the avatar's turn to speak, the only change is that the input speech tokens go from "silence" to "content"; there is no cold-start cost of "starting the model, setting up a connection, loading the reference image". The reference-image tokens were already computed and placed in the KV cache at the start of the session.

### 9.4 Look-ahead is nearly free

This is a big advantage of driving with speech tokens over driving with microphone audio <span class="tag i">Inferred (medium)</span>. When people speak, the mouth moves before the sound, so a lip-sync model ideally sees the audio a few hundred milliseconds into the future.

- For comparison: the public streaming avatar paper AvatarForcing [[15]](#ref-15) (Zhejiang University, Kuaishou Kling and others, 2026) is driven by real audio, and to see the future it has to wait an extra 0.48 s, which is most of its 0.51 s total latency.
- Muse's audio is generated by its own speech model, and generated faster than it is played. So when block n of video is generated, the tokens for the next few hundred milliseconds often already exist, and looking into the future **adds no extra latency**; only the first block of each reply has to wait a little. The blog does not say whether it is used, but it fits the design very naturally.

### 9.5 The compute budget: how 12 sessions per card is computed

- One session: each 320 ms of playback needs only 20 ms of compute <span class="tag b">Blog</span>, a 16× real-time margin.
- 12 sessions: 12 × 20 ms = 240 ms, 75% of 320 ms <span class="tag i">Inferred</span>. The remaining 25% is left for batch scheduling and deadline jitter. This matches the blog's "latency-aware dynamic batching": fill the GPU as much as possible while making sure no session exceeds its 320 ms deadline.
- Why stop at 2 steps instead of pushing for 1: the video side already takes only a few tens of milliseconds out of 870 ms, so cutting one more step barely changes what the user feels, and the main gain would be cost. Zuckerberg said on the October earnings call that Muse has not launched globally yet because compute is too expensive (as relayed by PPC Land [[19]](#ref-19)), which suggests that the optimization focus now is throughput and cost, not latency.

<a id="96-comparison"></a>
### 9.6 Comparison with public real-time avatar systems

| System | Organization | Steps | Speed / latency | Audio condition |
| --- | --- | --- | --- | --- |
| **Muse Realtime Avatar** | Meta | 2 (no CFG) | 2.5 ms/frame (GB200), 870 ms end to end, 448×768@25fps | VQ tokens from the speech model |
| AvatarForcing [[15]](#ref-15) | Zhejiang University / Kuaishou Kling and others | 1 | 34 ms/frame, 0.51 s latency (including 0.48 s look-ahead), 832×480@25fps | Streaming Wav2Vec |
| LiveTalk [[16]](#ref-16) | SJTU GAIR and others | 4 | First frame 0.33 s, 24.8 fps, 512×512; multi-turn average 1.16 s per turn | Qwen3-Omni streaming speech output |
| FlowAct-R1 [[17]](#ref-17) | ByteDance | 3 | First frame about 1.5 s (A100), 480p@25fps, FP8 | Whisper features |

None of these papers is from Meta, and none mentions Muse; they are listed only as references for similar technology. What they share with Muse: a bidirectional teacher distilled into a few-step causal student (the Self-Forcing / DMD family), the reference image as an attention sink, a rolling KV cache, and DiT and VAE decoding pipelined in parallel. Where Muse leads is a per-frame compute cost an order of magnitude lower (FP4 + 2 steps + a lot of kernel engineering), and using speech tokens rather than audio features, which removes the audio encoder and the look-ahead wait. LiveTalk is the public system closest to Muse's overall form: likewise a cascade of "speech LLM streaming output → video model".

### 9.7 What is certain and what is still unknown

- **Certain**: token-level streaming shared between voice and video, 8 frames per block in 20 ms, 870 ms end to end, a 2-step causal student, 12 sessions per GB200, interruptible at any time, over a hundred voices.
- **Not disclosed**: whether Realtime Voice is end-to-end or a cascade, the bitrate and codebooks of the speech tokens, whether look-ahead is used, how endpoint detection works, the streaming protocol. Meta has published no paper or model card, and the press coverage contains no interview details from the researchers.

## 10. Lip sync, expressions and body

- **Lip sync** <span class="tag b">Blog</span> The shared token stream keeps sound, lips and expressions in sync, and the lip sync dimension beats Runway Characters and HeyGen LiveAvatar. <span class="tag i">Inferred</span> There are no explicit visemes / blendshapes / 3DMM; the DiT learns end to end from tokens to pixels. The bidirectional teacher can see future audio and learns coarticulation patterns such as opening the mouth ahead of time, and the distilled student inherits this distribution.
- **Expressions / emotion** <span class="tag b">Blog</span> The tokens carry delivery, and expression intensity changes with how the speech is delivered; there is no explicit emotion-control interface.
- **Body** <span class="tag b">Blog</span> Full-body illustrations make gestures and change pose. <span class="tag i">Inferred (high)</span> Again there is no skeleton / SMPL intermediate representation; the gestures are a co-speech gesture distribution learned implicitly from large amounts of human video with audio. The mannerism dimension is a tie against Runway, which suggests this is not yet a strength.
- **Silence / listening** <span class="tag i">Inferred</span> With no speech, the token stream should be silence tokens, and the model generates idle motion such as blinking and slight sway. The blog does not say whether it produces "listening reactions" to the user's speech; Meta FAIR's Seamless Interaction [[13]](#ref-13) specifically studies listening behavior in two-person conversations.

## 11. Training data (not mentioned in the blog at all; everything below is inferred)

1. **Video base pretraining** <span class="tag i">High</span>: that animals, objects and illustrations can be made to "speak" suggests the base is an image-to-video model pretrained on massive general video (Meta has Movie Gen [[7]](#ref-7), as well as speech-driven character work such as MoCha [[9]](#ref-9)), rather than a dedicated model trained only on face data.
2. **Speaker / full-body talking video** <span class="tag i">High</span>: thousands to tens of thousands of hours of single-person video with synchronized audio (interviews, vlogs, lectures), covering head-and-shoulders to full body; it must be filtered for A/V desynchronization, multiple people, shot cuts and subtitle occlusion.
3. **Meta's own conversation data** <span class="tag i">Medium</span>: the Seamless Interaction dataset FAIR open-sourced in 2025 (4000+ hours of face-to-face two-person conversation [[13]](#ref-13)) covers exactly the expressions, gestures and listening reactions of natural conversation.
4. **Stylized data** <span class="tag i">Medium</span>: talking videos or synthetic data of anime / illustrated / 3D characters.
5. **Condition construction**: the audio of every training video has to go through the Muse Voice tokenizer to get VQ tokens.
6. **Distillation stage**: DMD / Self-Forcing depend mainly on the teacher's distribution and need essentially no paired real video (DMD2 [[4]](#ref-4) can additionally add a GAN loss and use a small amount of real data to improve quality).

## 12. Results and evaluation

<span class="tag b">Blog</span> Everything in this section comes from the blog [[1]](#ref-1).

- The comparison is against Runway Characters and HeyGen LiveAvatar, each using its native real-time call product; raters held 2–3 minute conversations, with identities matched.
- Overall preference: **78% vs 22%** (against Runway), **88% vs 12%** (against HeyGen).
- It leads on every dimension: facial expressiveness, motion naturalness, lip sync, character consistency and small movements; only mannerism is a statistical tie against Runway.
- For the evaluation figures and example videos, see [the blog post](https://research.meta.ai/blog/bringing-your-muse-to-life).

## 13. Related work

| Work | Relation |
| --- | --- |
| CausVid [[5]](#ref-5) | Not mentioned in the blog. The DMD distillation framework from a bidirectional teacher to a few-step block-causal student; the direct methodological source of Muse |
| Self-Forcing [[6]](#ref-6) | Training on self-generated context to fix autoregressive drift; named in the blog as used |
| DMD [[3]](#ref-3) / DMD2 [[4]](#ref-4) | Distribution matching distillation + CFG distillation; named in the blog as used |
| Meta MoCha [[9]](#ref-9) | Talking characters driven by speech + text, a likely technical predecessor |
| Meta Movie Gen [[7]](#ref-7) | Video foundation model and spatiotemporal VAE, a likely base |
| Seamless Interaction [[13]](#ref-13) | Two-person conversation motion data and models, a likely data source |
| Audio2Photoreal [[12]](#ref-12) / Codec Avatars | The alternative route: audio → 3D motion → neural rendering; Muse does not take this route |
| OmniHuman [[10]](#ref-10), Hallo3 [[11]](#ref-11) | Non-real-time audio-driven DiT avatars with a similar multi-condition CFG idea |
| DynaForcing [[18]](#ref-18) | The motion collapse problem when distilling avatars with Self-Forcing + DMD |

For detailed explanations of DMD, Self-Forcing, CFG distillation, 4-bit quantization and related techniques, see the companion post [Real-time video diffusion: DMD, Self-Forcing and inference acceleration](/deep-learning/en/fast-video-diffusion/).

## 14. Summary

The table below puts side by side, for each module, what the blog states and what this post infers.

| Module | Stated in the blog | Inferred (confidence) |
| --- | --- | --- |
| Driving signal | Speech tokens (VQs) go to both the audio decoder and the video model | Number of codebooks, bitrate, whether look-ahead is used (medium) |
| Backbone | Audio-driven Diffusion Transformer, block-causal | Video VAE compression ratio, 2–5B parameters, cross-attention injection of speech (medium / low) |
| Long-form generation | Reference media + rolling window, fixed-length KV cache, memory-aware positional encodings | RoPE time index remapped per window (medium) |
| Distillation | Bidirectional teacher with 40 steps and three-branch CFG → causal student with 2 steps and no CFG, Self-Forcing + DMD, preference 55% : 45% | CausVid-style ODE initialization (medium) |
| Inference engineering | 4-bit QAT, CUDA Graph, fused kernels, cache-aware routing, dynamic batching; 20 ms per block, 12 sessions per GB200 | 4-bit accounts for the bulk of the 8× throughput (medium) |
| End-to-end latency | About 870 ms | Video takes only a few tens of milliseconds; the bottleneck is endpoint detection and the LLM's first token (low) |
| Training data | None | General video pretraining + speaker video + conversation data (high / medium) |

## 15. Self-check

1. Why does Muse drive the video with speech tokens rather than waveforms or wav2vec features? What is the cost?
2. With 8 frames per block at 25 fps, what is the upper bound on the time to generate a block? How large a real-time margin does the blog's single-session compute time give?
3. How many network calls does the teacher need per block? And the student? How is each computed?
4. Under the assumptions of "4× in time, 8× in space, 16 channels, 2×2 patches", how many video tokens does a block of 8 frames have?
5. What role do the reference-image tokens play in attention? Why do they not take more compute as the session gets longer?
6. What problem is "memory-aware positional encoding" most likely solving? What would happen without it?
7. Why does a student distilled with DMD not need CFG at inference?
8. What problem does Self-Forcing solve? How is it related to DMD?
9. Of the 870 ms end-to-end latency, roughly how much is video generation? Why is "distilling to 2 steps is enough" a reasonable claim?
10. Compared with systems like AvatarForcing that are driven by microphone audio, why does Muse's look-ahead add almost no latency?

<details>
<summary>Answers</summary>
<ol>
<li>As soon as a speech token comes out, it can go to both the audio decoder and the video model, which removes the latency of waveform decoding and an audio encoder; the two branches come from the same token sequence and are synchronized by construction; and the tokens already encode phonemes and prosody. The cost is that the video model is tied to the speech tokenizer, so changing the speech model means retraining the conditioning branch (inferred).</li>
<li>$$8/25 = 0.32$$ seconds, that is, 320 ms. A single session takes 20 ms per block, and $$320/20 = 16$$, a 16× margin.</li>
<li>Teacher: 40 steps × 3 calls per step (three-branch CFG) = 120; student: 2 steps × 1 call = 2, a 60× reduction.</li>
<li>8 frames → 2 latent frames, each 96×56 → after patching 48×28 = 1344 tokens, so 2688 tokens per block.</li>
<li>The reference tokens sit at the front of the KV cache, and every block can attend to them, acting as an identity anchor (attention sink) that keeps appearance consistent across turns. Their K/V are computed only once at the start of the session and are then read-only, while the history window keeps only the latest W blocks, so the total length is fixed.</li>
<li>A conversation can go on for a long time; if RoPE used global frame numbers, the position indices would go far beyond the range seen in training and the picture would collapse. After remapping per window, in-window positions always stay within the training range (inferred).</li>
<li>CFG is used only on the teacher (real score) side, and the student matches the "distribution with guidance", so a single student call directly outputs a result with the effect of guidance.</li>
<li>It solves exposure bias in autoregressive generation: during training the context is real video, but at inference it is the model's own frames with errors, and the errors accumulate block by block. Self-Forcing is a way of producing training samples (rolling out block by block during training, as at inference); the loss is still DMD.</li>
<li>A rough 30–60 ms, about 5%; end-to-end latency is determined mainly by endpoint detection, the LLM's first token and the network. Cutting from 2 steps to 1 would barely affect latency, and the gain would mainly be cost.</li>
<li>The speech tokens are generated by Muse's own speech model faster than they are played, so when block n of video is generated, the tokens for the next few hundred milliseconds often already exist; microphone audio arrives only in real time, so looking into the future means waiting.</li>
</ol>
</details>

## 16. Key takeaways

- Muse's real-time avatar is an audio-driven block-causal DiT that generates frames directly in the video latent space, without going through 3D face or skeletal animation.
- **Token-level coupling**: one speech token stream drives both voice and video, giving low latency and built-in synchronization; it is worth borrowing whenever you control the TTS.
- **Quality comes from the teacher, speed from distillation**: a bidirectional teacher with 40 steps and three-branch CFG is distilled with Self-Forcing + DMD into a causal student with 2 steps and no CFG, cutting network calls by 60× while preference actually rises slightly.
- **Bounded context + a reference anchor** is the key to unbounded generation: the KV cache keeps only the reference and the latest few blocks, and the positional encoding needs special handling.
- **Inference engineering**: 4-bit QAT, CUDA Graph, fused kernels and dynamic batching bring each block to just 20 ms, so one GB200 runs 12 sessions.
- **The end-to-end latency bottleneck is on the conversation side**; once the video side is down to 2 steps, what remains is mostly a throughput and cost problem.
- **Open questions**: the bitrate and codebook structure of the speech tokens, whether there is look-ahead, whether a listening state is modeled, the parameter count, the VAE compression ratio, the scale of the training data.
- **Pitfalls**: the blog gives only conclusion-level numbers; the architecture details, shapes, parameter counts and training data are all inferred, so distinguish "blog" from "inferred" when citing; Self-Forcing is not a new loss but a way of producing training samples; 8 frames corresponding to 2 latent frames is only an estimate based on the common VAE configuration.

<p class="meta">All figures are original schematics, not official Meta figures.</p>
