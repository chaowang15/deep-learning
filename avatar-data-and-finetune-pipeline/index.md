---
date: 2026-12-02 19:20:00 -0800
updated: 2026-12-13 00:30:00 -0800
tags: [Diffusion, DMD, LoRA, Fine-tuning, Self-Forcing, Distillation, "Video & Avatar"]
keywords: >-
  speaker-specific 2D video avatar pipeline, video diffusion data cleaning, VFR to CFR, ffmpeg loudnorm, crop box EMA smoothing, Silero VAD, speech silence ratio sampling, 1+4k clip slicing, SyncNet offset filter, offline latent caching, causal 3D VAE, Wav2Vec2, Mimi, safetensors shards, hierarchical LoRA, PEFT rank_pattern, audio cross-attention LoRA, temporal attention LoRA, cross-time reference frame sampling, audio condition dropout, merge LoRA, Self-Forcing, DMD, ground-truth anchoring, Dynamic Collapse, distillation-compatible student fine-tuning, held-out evaluation, LSE-D, LSE-C, ArcFace CSIM, motion variance, head pose angular velocity, Wan2.1, DiffSynth-Studio, AURA, LiveTalk, InsightFace, FFmpeg.
summary: >-
  把“特定说话人 10–60+ 分钟长视频”变成可部署的 2–4 步专属实时数字人的纯 2D 视频扩散工程拆解，全链路代码骨架：阶段 1 数据清洗与离线预缓存（VFR→CFR 与响度归一、裁剪框 EMA 防抖、Silero VAD 切“说话段 + 15–20% 静音倾听段”、±40 ms 音画偏移过滤、因果 3D VAE 与 Wav2Vec2 / Mimi 离线缓存为 safetensors 切片）；阶段 2 双向音频驱动教师的分层 LoRA（PEFT rank_pattern 按模块名给 Audio Cross-Attn / 空间 Attn 与 FFN / 时间 Attn 分配不同秩，跨时段参考帧采样、音频条件 dropout、通用正则混训、冻结 VAE 与音频编码器）；阶段 3 搬进 2–4 步因果学生的两条路径（合并教师 LoRA + 轻量 Self-Forcing + DMD + 真值锚定 vs 跳过教师做蒸馏兼容微调），附超参起点表；阶段 4 按时间段切分的留出集评测（LSE-D / LSE-C、ArcFace CSIM、动态幅度、参考帧跨时段一致性）与判据表。附经核实的开源工具链接速查表，以及一个 CPU 几秒跑完的 VAD 切片 + 分层 LoRA 注入器验证脚本。
layout: note
title: "特定说话人 2D 视频数字人定制管线：数据清洗、分层微调与专属蒸馏代码拆解"
description: "Engineering walkthrough of a pure 2D video-diffusion pipeline for a speaker-specific real-time avatar: offline data cleaning and latent pre-caching (CFR, loudness, crop smoothing, Silero VAD with 15-20% silence clips, SyncNet offset filter, causal 3D VAE and Wav2Vec2/Mimi caches), hierarchical LoRA on the bidirectional teacher (PEFT rank_pattern, cross-time reference frames, audio dropout), moving the style into a 2-4 step causal student (merge + Self-Forcing + DMD + ground-truth anchoring vs distillation-compatible student tuning), held-out evaluation (LSE, CSIM, motion variance, cross-reference consistency), a verified open-source tool table, and a CPU simulation of VAD slicing and hierarchical LoRA injection."
---

<style>
.paf{margin:1.6em 0}
.paf svg{width:100%;height:auto;display:block}
.paf img{width:100%;height:auto;display:block}
.paf figcaption{color:#667085;font-size:.9em;margin-top:.5em;line-height:1.6}
.paf svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;fill:#202124;stroke:none}
.paf svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#202124;stroke:none}
.paf svg .sm{font-size:11.5px;fill:#667085}
.paf svg .xs{font-size:10.5px;fill:#667085}
.paf svg .lbl{font-size:13px;font-weight:600}
.paf svg .box{fill:#fff;stroke:#202124;stroke-width:1.3}
.paf svg .io{fill:#f3f5f7;stroke:#667085;stroke-width:1.2}
.paf svg .blue{fill:#e6eef6;stroke:#2f5d8a;stroke-width:1.5}
.paf svg .warm{fill:#f8ece0;stroke:#b5651d;stroke-width:1.5}
.paf svg .green{fill:#e5f1e7;stroke:#3f7a4f;stroke-width:1.5}
.paf svg .violet{fill:#efe8f6;stroke:#6a4c93;stroke-width:1.5}
.paf svg .red{fill:#f9e4e1;stroke:#b3402f;stroke-width:1.5}
.paf svg .dash{stroke-dasharray:5 4}
.paf svg .arr{fill:none;stroke:#202124;stroke-width:1.4}
.paf svg .arr.a{stroke:#2f5d8a} .paf svg .arr.w{stroke:#b5651d} .paf svg .arr.g{stroke:#3f7a4f} .paf svg .arr.v{stroke:#6a4c93} .paf svg .arr.r{stroke:#b3402f}
</style>

<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
 <marker id="pd-ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#202124" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="pd-ah-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#2f5d8a" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="pd-ah-w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b5651d" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="pd-ah-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#3f7a4f" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="pd-ah-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#6a4c93" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="pd-ah-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b3402f" d="M0,0 L10,5 L0,10 z"/></marker>
</defs></svg>

# 特定说话人 2D 视频数字人定制管线：数据清洗、分层微调与专属蒸馏代码拆解

[上一篇](/deep-learning/personal-avatar-finetuning/)讲清了“为什么单图学不到动态身份、应该怎样选路线”。这一篇只走其中**最适合工程落地的一条：纯 2D 视频扩散**，并且只回答一个问题：**手里有一段某个说话人的原始长视频（10–60 分钟以上），具体要跑哪些脚本，才能得到一个 2–4 步、能流式运行的专属数字人？**

我们把整条管线拆成四个阶段——离线数据清洗与预缓存、双向教师的分层 LoRA（见[LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)）微调、搬进因果学生的专属蒸馏、留出集自动评测——每个阶段给出可以直接改写的代码骨架、必须遵守的数字约束，以及精确的开源仓库链接。本文所有“经验起点”和“估算”都明确标注，没有一项在特定硬件上实测。

## 参考资料

本文的方法论承接[上一篇](/deep-learning/personal-avatar-finetuning/)的 PSO [[7]](#ref-7)、Uni-DAD [[8]](#ref-8)、LoRA [[9]](#ref-9) 等结论；底座与蒸馏配方参考 Wan 2.1 [[1]](#ref-1)、Self-Forcing [[2]](#ref-2)、DMD2 [[10]](#ref-10)、AURA [[3]](#ref-3)、LiveTalk [[4]](#ref-4)；数据与评测工具来自 FFmpeg、Silero VAD、SyncNet、InsightFace 等公开仓库（链接都用 HTTP 请求核实过可以访问，文件名来自仓库文件树）。**作者的经验判断、估算与设计推断（显存节省比例、超参起点、判据阈值等）都标了“经验起点”“估算”或“推断”；代码块是“骨架”，函数名里非开源仓库自带的部分是本文自拟，需要对照具体底座的代码接线。**

- <a id="ref-1"></a>**[1] Wan 2.1**：Wan Team. *Wan: Open and Advanced Large-Scale Video Generative Models*. 2025. [arXiv:2503.20314](https://arxiv.org/abs/2503.20314)，[代码](https://github.com/Wan-Video/Wan2.1)，[1.3B 权重](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)。因果 3D VAE（时间 4×、空间 8×）+ 视频 DiT，本文假设的底座。
- <a id="ref-2"></a>**[2] Self-Forcing**：Xun Huang 等. *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*. 2025. [arXiv:2506.08009](https://arxiv.org/abs/2506.08009)，[代码](https://github.com/guandeh17/Self-Forcing)。仓库里有 `model/dmd.py`、`trainer/distillation.py`、`model/gan.py`、`model/ode_regression.py`，是阶段 3 的参考实现。
- <a id="ref-3"></a>**[3] AURA**：Nathaniel Cohen 等. *AURA: AUdio-dRiven streaming Avatar*. 2026. [arXiv:2611.26540](https://arxiv.org/abs/2611.26540)，[代码](https://github.com/kyutai-labs/aura)。Mimi 语音特征、块因果、滚动 KV Cache 的开源数字人；仓库含 `aura/audio.py`、`aura/kv_cache.py`、`aura/pipeline.py`，权重非商用许可。
- <a id="ref-4"></a>**[4] LiveTalk**：Ethan Chern 等. *LiveTalk: Real-Time Multimodal Interactive Video Diffusion via Improved On-Policy Distillation*. 2025. [arXiv:2512.23576](https://arxiv.org/abs/2512.23576)，[代码](https://github.com/GAIR-NLP/LiveTalk)。仓库含 `configs/ode.yaml`、`configs/dmd.yaml`、`configs/merge_lora_1B.yaml`、`model/wav2vec.py`，是“教师 → ODE 回归 → DMD → 因果学生”的音频驱动实例。
- <a id="ref-5"></a>**[5] SyncNet**：Joon Son Chung, Andrew Zisserman. *Out of time: automated lip sync in the wild*. ACCV Workshop 2016. 代码：[syncnet_python](https://github.com/joonson/syncnet_python)（`run_pipeline.py`、`run_syncnet.py`、`SyncNetInstance.py`）。LatentSync 的评测目录也带 SyncNet 置信度脚本：[bytedance/LatentSync](https://github.com/bytedance/LatentSync) 的 `eval/eval_sync_conf.py`。
- <a id="ref-6"></a>**[6] ArcFace / InsightFace**：Jiankang Deng 等. *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*. CVPR 2019. [arXiv:1801.07698](https://arxiv.org/abs/1801.07698)；代码：[deepinsight/insightface](https://github.com/deepinsight/insightface)（`python-package` 提供 `FaceAnalysis`，`recognition/arcface_torch` 是训练代码）。
- <a id="ref-7"></a>**[7] PSO**：Zichen Miao 等. *Tuning Timestep-Distilled Diffusion Model using Pairwise Sample Optimization*. ICLR 2025. [arXiv:2410.03190](https://arxiv.org/abs/2410.03190)。朴素扩散损失微调少步模型会得到模糊退化的输出。
- <a id="ref-8"></a>**[8] Uni-DAD**：Yara Bahram 等. *Uni-DAD*. 2025. [arXiv:2511.18281](https://arxiv.org/abs/2511.18281)。单阶段“蒸馏 + 适配”：双域 DMD + 多头 GAN（图像上验证）。
- <a id="ref-9"></a>**[9] LoRA 与 PEFT**：Edward Hu 等. *LoRA*. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)；库：[huggingface/peft](https://github.com/huggingface/peft)，`LoraConfig` 支持按模块名正则指定 `rank_pattern` / `alpha_pattern`。
- <a id="ref-10"></a>**[10] DMD2**：Tianwei Yin 等. *Improved Distribution Matching Distillation for Fast Image Synthesis*. NeurIPS 2024. [arXiv:2405.14867](https://arxiv.org/abs/2405.14867)。
- <a id="ref-11"></a>**[11] Silero VAD、FFmpeg、DiffSynth-Studio**：[snakers4/silero-vad](https://github.com/snakers4/silero-vad)（`get_speech_timestamps`）；[FFmpeg/FFmpeg](https://github.com/FFmpeg/FFmpeg)；[modelscope/DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)（`examples/wanvideo` 含 `model_training`、`model_inference_low_vram` 等目录，支持 Wan 系 LoRA 训练）。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 通用模型与专属模型“结构相同、权重不同”；为什么要拆成四个阶段 |
| 2 | 符号约定 | 帧率、`1+4k`、latent 形状、缓存字段 |
| 3 | 整条管线全景 | 四阶段流程图、每阶段的输入输出与产物 |
| 4 | 阶段 1：数据清洗与预缓存 | CFR 与音轨标准化、裁剪防抖、VAD 切分与配比、±40 ms 过滤、`(latent, audio_feat, ref_latent)` 缓存 |
| 5 | 阶段 2：教师的分层 LoRA | 按模块名分组注入、跨时段参考帧、音频 dropout、冻结项、训练循环 |
| 6 | 阶段 3：搬进 2–4 步学生 | 路径 1（合并 + Self-Forcing + DMD + 真值锚定）vs 路径 2（直接蒸馏兼容微调）、超参表 |
| 7 | 阶段 4：留出集自动评测 | 时间段切分、四类指标脚本、判据表 |
| 8 | 开源工具速查表 | 每个仓库负责哪个环节 |
| 9 | CPU 验证实验 | VAD 切片 + 分层 LoRA 注入器的断言与图 |
| 10–12 | 总结、自检、要点回顾 | |

### 前置知识

- **LoRA**：[LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)；分层注入的动机见[上一篇第 4.6 节](/deep-learning/personal-avatar-finetuning/#46-同时学到嘴形纹理和头动一个分层配方)。
- **因果 3D VAE 与 `1+4k` 对齐**（VAE 基础见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）：[视频 DiT 与 VAE 篇第 4 节](/deep-learning/video-dit-vae/#4-14k-因果-3d-vae)，以及[开源架构篇第 8.1 节](/deep-learning/realtime-avatar-open-arch/#81-时间-4-压缩与-14k-对齐)。
- **DMD、Self-Forcing**：[快速视频扩散篇第 4 节](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏)和[第 7 节](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样)。
- **音频编码器、SyncNet、Dynamic Collapse**：[音频驱动篇第 4 节](/deep-learning/audio-driven-lipsync/#4-连续语音编码器路线)、[第 9.1 节](/deep-learning/audio-driven-lipsync/#91-syncnetlse-d-与-lse-c)、[第 9.4 节](/deep-learning/audio-driven-lipsync/#94-dynamic-collapse为什么蒸馏后嘴型和动作变小)。
- **为什么专属微调要分层、为什么不能直接 LoRA 学生**：[上一篇第 4.2 节](/deep-learning/personal-avatar-finetuning/#42-为什么普通-flow-matching-lora-会破坏-dmd-学生)。

## 1. 背景

### 1.1 同一台发动机，换了一套“肌肉记忆”

通用零样本数字人模型（例如[Muse 类方案](/deep-learning/muse-realtime-avatar/)）像一位“什么角色都能演、但每个都演得像大众脸”的演员。它的结构已经定型：因果 3D VAE 把视频压成 latent，DiT 在 latent 上去噪，音频通过 cross-attention（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）注入，参考图提供身份，蒸馏后的学生用 2–4 步流式输出。

给**特定说话人**定制时，这套结构一点都不用改。唯一的差别是权重：把该说话人 10–60+ 分钟的长视频压进一小组低秩权重，让“通用的音频到画面映射”收敛成**这个人**的口型习惯、牙齿与口腔细节、微表情和头部动作节奏。所以定制管线不是在造新模型，而是在做一件看似平淡、实则决定成败的事：**把原始素材变成干净、对齐、可复用的训练数据，再用对的损失把专属分布一层层搬到实时学生里**。

### 1.2 为什么要拆成四个阶段

直接把手机录的长视频喂给训练脚本，会同时踩四个坑：

1. **数据脏**：可变帧率让音画漂移，裁剪框抖动被模型学成“头部抖动”，低头看稿、镜头切换被当成正常动作。
2. **训练贵**：每个 step 都在线跑 VAE 编码和语音编码，白白占显存和时间。
3. **学得糊**：所有线性层统一 rank 的 LoRA 会让口型、纹理、头动互相干扰，也容易背背景。
4. **搬不进学生**：实时部署的 2–4 步学生不能用普通 Flow Matching（见[Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)）微调（[上一篇第 4.2 节](/deep-learning/personal-avatar-finetuning/#42-为什么普通-flow-matching-lora-会破坏-dmd-学生)）。

四个阶段正好对应这四个坑；最后一个阶段负责证明“真的学到了”而不是“背了训练视频”。

### 1.3 读完应该知道什么

读完应能：写出 CFR/响度归一的 ffmpeg 命令；用 VAD 切出满足 `1+4k` 与 15–20% 静音配比的片段；按时间段切分训练与留出集；设计缓存格式并说明为什么要离线缓存；用 PEFT 按模块名给不同模块不同秩；解释跨时段参考帧、音频 dropout（见[神经网络基础第 3.3.3 节](/deep-learning/nn-basics/#333-dropout)）如何防过拟合（见[神经网络基础第 3.3.1 节](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)）；比较两条蒸馏路径需要保留哪些损失项；写出四类评测指标并用判据表诊断“过拟合 / 变僵 / 音画漂移”。第 9 节的 CPU 脚本把其中两块核心逻辑（切片器与 LoRA 注入器）跑通并加了断言。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$f$$ | 帧率，统一为 25 fps | `FPS` | 标量 |
| $$k$$ | 切片长度参数，片段帧数 $$T = 1+4k$$ | `k` | 整数 |
| $$z$$ | 因果 3D VAE 编码得到的 latent，时间 $$T_l = 1+k$$ | `latent` | $$(C_z, T_l, h, w)$$，Wan 2.1 里 $$C_z=16$$ |
| $$a$$ | 与 latent 帧对齐的音频特征 | `audio_feat` | $$(T_l, d_a)$$ 或 $$(T_a, d_a)$$ |
| $$z_{\text{ref}}$$ | 参考图 latent（来自同一说话人不同时间段） | `ref_latent` | $$(C_z, 1, h, w)$$ |
| $$r_g,\ \alpha_g$$ | 分层 LoRA 第 $$g$$ 组的秩与缩放 | `rank_pattern`, `alpha_pattern` | 标量 |
| $$p_a$$ | 音频条件 dropout 概率 | `p_audio_drop` | 标量 |
| $$\rho_{\text{sil}}$$ | 静音 / 倾听帧占比，目标 $$[0.15, 0.20]$$ | `ratio` | 标量 |
| $$\delta$$ | 音画偏移，要求 $$\lvert\delta\rvert\le 40$$ ms | `offset_ms` | 标量 |

## 3. 整条定制管线全景

<figure class="paf">
<svg viewBox="0 0 1040 470" role="img" aria-label="四阶段定制管线">
 <rect class="io" x="20" y="20" width="140" height="70" rx="8"/><text class="lbl" x="90" y="50" text-anchor="middle">原始长视频</text><text class="xs" x="90" y="70" text-anchor="middle">10–60+ 分钟，VFR</text>
 <path class="arr" d="M160 55 H200" marker-end="url(#pd-ah)"/>
 <rect class="blue" x="204" y="20" width="200" height="70" rx="8"/><text class="lbl" x="304" y="46" text-anchor="middle">阶段 1　清洗 + 预缓存</text><text class="xs" x="304" y="66" text-anchor="middle">离线，CPU / 单卡，一次性</text>
 <path class="arr" d="M404 55 H444" marker-end="url(#pd-ah)"/>
 <rect class="warm" x="448" y="20" width="200" height="70" rx="8"/><text class="lbl" x="548" y="46" text-anchor="middle">阶段 2　教师分层 LoRA</text><text class="xs" x="548" y="66" text-anchor="middle">双向、多步，标准 FM 损失</text>
 <path class="arr" d="M648 55 H688" marker-end="url(#pd-ah)"/>
 <rect class="violet" x="692" y="20" width="170" height="70" rx="8"/><text class="lbl" x="777" y="46" text-anchor="middle">阶段 3　专属蒸馏</text><text class="xs" x="777" y="66" text-anchor="middle">2–4 步因果学生</text>
 <path class="arr" d="M862 55 H902" marker-end="url(#pd-ah)"/>
 <rect class="green" x="906" y="20" width="116" height="70" rx="8"/><text class="lbl" x="964" y="46" text-anchor="middle">专属实时模型</text><text class="xs" x="964" y="66" text-anchor="middle">16GB 卡部署</text>
 <path class="arr dash r" d="M548 90 V118 H304 V94" marker-end="url(#pd-ah-r)"/>
 <path class="arr dash r" d="M777 90 V132 H304" />
 <text class="xs" x="426" y="112" text-anchor="middle">阶段 4 在每个阶段后评测（留出集）</text>
 <rect class="red" x="204" y="138" width="658" height="40" rx="8"/><text class="lbl" x="533" y="163" text-anchor="middle">阶段 4　留出集自动评测：LSE-D/C · CSIM · 动态幅度 · 参考帧跨时段一致性</text>
 <text class="lbl" x="20" y="214">每阶段的具体动作</text>
 <rect class="box" x="20" y="226" width="236" height="214" rx="8"/>
 <text class="sm" x="32" y="248">1.1 VFR → CFR 25 fps</text><text class="sm" x="32" y="268">　　16 kHz 单声道 + 响度归一</text>
 <text class="sm" x="32" y="292">1.2 裁剪框 EMA 防抖</text>
 <text class="sm" x="32" y="316">1.3 Silero VAD 切分</text><text class="sm" x="32" y="336">　　说话段 + 15–20% 静音/倾听</text><text class="sm" x="32" y="356">　　剔除切镜头、低头看稿</text>
 <text class="sm" x="32" y="380">1.4 ±40 ms 偏移过滤</text><text class="sm" x="32" y="400">　　VAE + 语音编码器离线缓存</text><text class="xs" x="32" y="424">产物：safetensors 切片 + 参考帧库</text>
 <rect class="box" x="272" y="226" width="236" height="214" rx="8"/>
 <text class="sm" x="284" y="248">PEFT 按模块名分层注入</text>
 <text class="sm" x="284" y="272">· Audio Cross-Attn：高秩</text><text class="sm" x="284" y="292">· 空间 Attn / FFN：中秩</text><text class="sm" x="284" y="312">· 时间 Attn：低秩</text>
 <text class="sm" x="284" y="338">跨时段随机参考帧</text><text class="sm" x="284" y="358">音频 / 参考 / 文本条件 dropout</text><text class="sm" x="284" y="378">通用样本 20–30% 正则混训</text>
 <text class="xs" x="284" y="424">产物：教师 LoRA（几十到百 MB 量级）</text>
 <rect class="box" x="524" y="226" width="236" height="214" rx="8"/>
 <text class="sm" x="536" y="248">路径 1（上限最高）</text><text class="sm" x="536" y="268">　合并教师 LoRA → real score</text><text class="sm" x="536" y="288">　Self-Forcing + DMD</text><text class="sm" x="536" y="308">　+ 真值锚定防 Dynamic Collapse</text>
 <text class="sm" x="536" y="336">路径 2（成本最低）</text><text class="sm" x="536" y="356">　学生 LoRA + DMD/GAN</text><text class="sm" x="536" y="376">　+ 冻结旧学生锚定</text>
 <text class="xs" x="536" y="424">产物：2–4 步学生（可热插拔 LoRA）</text>
 <rect class="box" x="776" y="226" width="246" height="214" rx="8"/>
 <text class="sm" x="788" y="248">严格按时间段切分留出集</text><text class="sm" x="788" y="272">LSE-D / LSE-C：口型同步</text><text class="sm" x="788" y="292">ArcFace CSIM：身份相似度</text><text class="sm" x="788" y="312">嘴部 / 表情方差、头姿角速度</text><text class="sm" x="788" y="332">　→ 检测 Dynamic Collapse</text><text class="sm" x="788" y="356">换不同时段参考帧看稳定性</text>
 <text class="xs" x="788" y="424">产物：指标表 + 判据诊断</text>
</svg>
<figcaption><b>图 1　四阶段定制管线。</b> 阶段 1 一次性离线完成；阶段 2 在双向教师上做分层 LoRA；阶段 3 把专属分布搬进 2–4 步因果学生；阶段 4 在每个阶段之后用同一份留出集评测。底层架构与通用模型完全一致，唯一的差别是权重被特定说话人的长视频改写。</figcaption>
</figure>

**与通用零样本模型的唯一结构差异。** 通用模型把“任何人 × 任何声音”的分布压进权重，对新用户只能靠一张参考图指定长相；专属管线保持**同样的 VAE、DiT、音频接口、蒸馏配方**，只把一个说话人的长视频压进低秩权重，让音频到运动的映射向该说话人偏移。这带来三条重要推论：

- 专属权重可以是**可热插拔的 LoRA**，通用底座不动；
- 数据决定上限：同样的结构，数据清洗质量不同，结果差距往往大于超参差距；
- 专属化的风险全部来自“数据太窄”：背景、起始姿态、训练台词都可能被背下来，这就是第 5.2 节防遗忘与防过拟合要做的事。

## 4. 阶段 1：数据清洗与特征预缓存

目标产物：一个目录，里面是若干**长度严格满足 `1+4k` 的切片**，每个切片已经编码成 `(latent, audio_feat)`，外加一个**参考帧库**；训练与留出集已按时间段分好。下面按 Step 1.1 到 1.4 逐步给代码。

<figure class="paf">
<svg viewBox="0 0 1040 250" role="img" aria-label="阶段 1 数据清洗流程">
 <rect class="io" x="10" y="20" width="110" height="60" rx="8"/><text class="lbl" x="65" y="46" text-anchor="middle">raw.mov</text><text class="xs" x="65" y="64" text-anchor="middle">VFR / 多声道</text>
 <path class="arr" d="M120 50 H146" marker-end="url(#pd-ah)"/>
 <rect class="blue" x="150" y="20" width="150" height="60" rx="8"/><text class="lbl" x="225" y="44" text-anchor="middle">1.1 CFR + 音轨</text><text class="xs" x="225" y="64" text-anchor="middle">25 fps · 16 kHz · LUFS</text>
 <path class="arr" d="M300 50 H326" marker-end="url(#pd-ah)"/>
 <rect class="blue" x="330" y="20" width="150" height="60" rx="8"/><text class="lbl" x="405" y="44" text-anchor="middle">1.2 稳定裁剪</text><text class="xs" x="405" y="64" text-anchor="middle">固定框 + EMA 平滑</text>
 <path class="arr" d="M480 50 H506" marker-end="url(#pd-ah)"/>
 <rect class="blue" x="510" y="20" width="150" height="60" rx="8"/><text class="lbl" x="585" y="44" text-anchor="middle">1.3 VAD 切分</text><text class="xs" x="585" y="64" text-anchor="middle">说话 + 15–20% 静音</text>
 <path class="arr" d="M660 50 H686" marker-end="url(#pd-ah)"/>
 <rect class="blue" x="690" y="20" width="150" height="60" rx="8"/><text class="lbl" x="765" y="44" text-anchor="middle">1.4 偏移过滤</text><text class="xs" x="765" y="64" text-anchor="middle">|δ| ≤ 40 ms</text>
 <path class="arr" d="M840 50 H866" marker-end="url(#pd-ah)"/>
 <rect class="green" x="870" y="20" width="160" height="60" rx="8"/><text class="lbl" x="950" y="44" text-anchor="middle">离线预缓存</text><text class="xs" x="950" y="64" text-anchor="middle">VAE + 语音编码器</text>
 <rect class="box dash" x="150" y="110" width="150" height="110" rx="6"/>
 <text class="xs" x="160" y="132">丢弃：</text><text class="xs" x="160" y="150">· 变速导致的漂移</text><text class="xs" x="160" y="168">· 响度不一致</text>
 <rect class="box dash" x="510" y="110" width="150" height="110" rx="6"/>
 <text class="xs" x="520" y="132">丢弃：</text><text class="xs" x="520" y="150">· 镜头切换</text><text class="xs" x="520" y="168">· 低头看稿 / 手挡嘴</text><text class="xs" x="520" y="186">· 非 1+4k 的尾巴</text>
 <rect class="box dash" x="690" y="110" width="150" height="110" rx="6"/>
 <text class="xs" x="700" y="132">丢弃：</text><text class="xs" x="700" y="150">· |δ| &gt; 40 ms 的片段</text><text class="xs" x="700" y="168">· 检测失败的片段</text>
 <rect class="box dash" x="870" y="110" width="160" height="110" rx="6"/>
 <text class="xs" x="880" y="132">写出：</text><text class="mono" x="880" y="150">clip_0001.safetensors</text><text class="mono" x="880" y="168">ref_bank.safetensors</text><text class="mono" x="880" y="186">split.json</text>
 <path class="arr dash" d="M225 80 V108"/><path class="arr dash" d="M585 80 V108"/><path class="arr dash" d="M765 80 V108"/><path class="arr dash g" d="M950 80 V108"/>
</svg>
<figcaption><b>图 2　阶段 1 的数据流。</b> 每一步都只做一件事、都有明确的“丢弃清单”；最后一步把切片编码成张量缓存，并写出参考帧库与训练 / 留出集划分。</figcaption>
</figure>

### 4.1 Step 1.1：VFR → CFR 与音轨标准化

手机录的视频常常是可变帧率（VFR）：时间戳并不等间隔。按“第 $$i$$ 帧对应 $$40i$$ ms”去切音频，越往后音画偏得越多。先统一成 25 fps 恒定帧率（CFR），**再**从转好的文件里提取音轨，并做响度归一，让不同录制场次的音量一致：

```bash
# 1) 视频：VFR -> 25 fps CFR（-fps_mode cfr 是新版 FFmpeg 的写法，旧版用 -vsync cfr）
ffmpeg -i raw.mov -vf "fps=25,scale=-2:720" -fps_mode cfr \
       -c:v libx264 -crf 14 -preset slow -pix_fmt yuv420p -an clean_25fps.mp4

# 2) 音频：从原文件提取，单声道 16 kHz，EBU R128 响度归一到 -23 LUFS
ffmpeg -i raw.mov -vn -ac 1 -ar 16000 \
       -af "loudnorm=I=-23:TP=-2:LRA=11,aresample=16000" clean_16k.wav

# 3) 检查：帧率与时长必须一致
ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate,r_frame_rate,nb_frames clean_25fps.mp4
ffprobe -v error -show_entries format=duration clean_16k.wav
```

注意三点：音频必须从**原始文件**提取，不要从重编码后的视频提取；视频和音频的**起点必须相同**（不要给两条命令设置不同的 `-ss`）；`r_frame_rate` 与 `avg_frame_rate` 应都是 `25/1`，否则说明 CFR 没生效。FFmpeg 官方仓库在 [FFmpeg/FFmpeg](https://github.com/FFmpeg/FFmpeg)。

### 4.2 Step 1.2：人脸 / 头肩稳定裁剪与防抖

数字人的输入是固定画幅的头肩画面。常见错误是**每帧都按人脸检测框重新裁剪**：检测框有几个像素的随机抖动，裁出来的画面就整体抖动；模型会把这种“背景在抖”学成“头在抖”。正确做法：

1. 先对整段视频跑一遍人脸检测，得到每帧的 $$(c_x, c_y, s)$$（中心与边长）；
2. 用**固定的目标比例**（例如以人脸框边长的 2.4 倍作为头肩裁剪框）；
3. 对框坐标做指数滑动平均（EMA）平滑，再按平滑后的框裁剪缩放：

$$
\hat b_t=\alpha\, b_t+(1-\alpha)\,\hat b_{t-1},\qquad \alpha\in[0.1,0.2] \qquad(1)
$$

<span id="eq-1"></span>

$$\alpha$$ 越小越稳，但对真实的大幅度移动反应越慢；$$0.1$$–$$0.2$$ 是经验起点。人脸检测可用 [InsightFace](https://github.com/deepinsight/insightface) 的 `FaceAnalysis`，也可用 [MediaPipe](https://github.com/google-ai-edge/mediapipe)；下面用 InsightFace：

```python
import cv2, numpy as np
from insightface.app import FaceAnalysis

app = FaceAnalysis()                      # 默认 buffalo_l 模型包（见 InsightFace README）
app.prepare(ctx_id=0, det_size=(640, 640))  # ctx_id=-1 为 CPU

def detect_boxes(video_path):
    cap, boxes = cv2.VideoCapture(video_path), []
    while True:
        ok, frame = cap.read()
        if not ok: break
        faces = app.get(frame)
        if not faces:                     # 检测失败：沿用上一帧，同时记为 bad
            boxes.append((*(boxes[-1][:3] if boxes else (0, 0, 0)), False)); continue
        x1, y1, x2, y2 = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])).bbox
        boxes.append(((x1+x2)/2, (y1+y2)/2, max(x2-x1, y2-y1), True))
    return np.array(boxes, dtype=np.float64)   # (T, 4): cx, cy, size, ok

def ema_smooth(box, alpha=0.15):               # 式 (1)；对 (cx, cy, size) 平滑
    out = box.copy()
    for t in range(1, len(box)):
        out[t, :3] = alpha * box[t, :3] + (1 - alpha) * out[t - 1, :3]
    return out

def crop_video(video_path, boxes, out_path, ratio=2.4, out_size=512, fps=25):
    sm = ema_smooth(boxes)
    cap = cv2.VideoCapture(video_path)
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_size, out_size))
    for t in range(len(sm)):
        ok, frame = cap.read()
        cx, cy, s = sm[t, :3]; half = ratio * s / 2
        M = np.float32([[out_size/(2*half), 0, -(cx-half)*out_size/(2*half)],
                        [0, out_size/(2*half), -(cy-half)*out_size/(2*half)]])
        vw.write(cv2.warpAffine(frame, M, (out_size, out_size), flags=cv2.INTER_AREA,
                                borderMode=cv2.BORDER_REPLICATE))
    vw.release()
```

另外两个细节：大幅度转头 / 站起时检测框会真的大范围移动，EMA（见[神经网络基础第 3.2.3 节](/deep-learning/nn-basics/#323-ema参数的滑动平均)）会滞后，**这类片段应该用阶段 1.3 的坏帧掩码丢掉，而不是硬裁**；写 mp4 会再压缩一次，生产环境应改成写 PNG 序列或直接把裁好的帧送进 VAE 编码，避免二次压缩损失牙齿与口腔细节。第 9 节的脚本验证了式 (1)：在合成的 3 px 检测抖动上，EMA 把逐帧抖动降到约原来的十分之一。

### 4.3 Step 1.3：VAD 自动切分“说话段 + 15–20% 静音/倾听段”

**切分的目标不是“切成短句”，而是同时满足四个约束：**

1. **说话段**按语音活动切，不在词中间切；
2. **静音 / 倾听段**占总帧数的 15–20%（原因见[上一篇第 8.3 节](/deep-learning/personal-avatar-finetuning/#83-内容分布配比)：对话数字人大部分时间在待机或倾听）；
3. 每个切片长度严格是 $$1+4k$$ 帧（因果 3D VAE 的首帧单独成一个 latent 帧，其余每 4 帧一个 latent 帧；不满足就编码不出整数个 latent 帧，见[视频 DiT 与 VAE 篇第 4 节](/deep-learning/video-dit-vae/#4-14k-因果-3d-vae)）；
4. **剔除坏帧**：镜头切换、低头看稿、手挡嘴、检测失败的帧不进任何切片。

**为什么静音段必须保留自然眨眼和轻微呼吸晃动？** 静音段是模型学习“不说话时的这个人”的唯一来源：闭着嘴、眨眼、轻微点头、换气时肩膀的起伏。如果把静音段剪成“绝对静止”的帧（例如用 VAD 把有任何运动的帧都当成说话），模型就会在静音时僵住；如果只留静音而不含这些自然小动作，倾听状态会像照片。因此静音段**只依据音频**判定，不按画面运动过滤；画面上只剔除镜头切换与低头看稿这类“不属于这个人待机状态”的内容。

下面是可以运行的核心切分逻辑（Silero VAD 给语音时间戳，其余是纯 Python）：

```python
import numpy as np, torch
from silero_vad import load_silero_vad, read_audio, get_speech_timestamps  # snakers4/silero-vad

FPS, SR = 25, 16000

def vad_segments(wav_path, min_speech_ms=400, min_silence_ms=300):
    model = load_silero_vad()
    wav = read_audio(wav_path, sampling_rate=SR)
    ts = get_speech_timestamps(wav, model, sampling_rate=SR, return_seconds=True,
                               min_speech_duration_ms=min_speech_ms,
                               min_silence_duration_ms=min_silence_ms)
    return [(round(t["start"]*FPS), round(t["end"]*FPS)) for t in ts]   # 帧区间 [a, b)

def silence_candidates(speech, n_frames, bad, min_len=FPS, pad=3):
    """两段语音之间的间隙 = 静音/倾听候选。两端各退 pad 帧（吸气、闭唇的尾巴算语音），
    并在坏帧处断开。"""
    out, prev = [], 0
    for a, b in list(speech) + [(n_frames, n_frames)]:
        g0, g1, prev = prev + pad, a - pad, b
        s = g0
        for i in range(g0, g1 + 1):
            if i == g1 or bad[i]:
                if i - s >= min_len: out.append((s, i))
                s = i + 1
    return out

def slice_1p4k(seg, kmin=8, kmax=24):
    """把 [a, b) 切成长度恰为 1+4k 的片段（k 在 [kmin, kmax]），尾巴不足就丢，绝不补帧。"""
    a, b, clips = seg[0], seg[1], []
    while True:
        k = min(kmax, (b - a - 1) // 4)
        if k < kmin: break
        clips.append((a, a + 1 + 4 * k)); a += 1 + 4 * k
    return clips

def sample_silence_to_ratio(speech_clips, sil_clips, lo=0.15, hi=0.20, seed=0):
    """随机挑静音片段，使 静音帧 / 总帧 落在 [lo, hi]。"""
    rng = np.random.default_rng(seed)
    sp = sum(b - a for a, b in speech_clips); acc = 0; chosen = []
    for i in rng.permutation(len(sil_clips)):
        a, b = sil_clips[i]
        if (acc + b - a) / (sp + acc + b - a) <= hi: chosen.append(sil_clips[i]); acc += b - a
        if acc / (sp + acc) >= (lo + hi) / 2: break
    return chosen, acc / (sp + acc)
```

调用顺序：`vad_segments` → 每段 `slice_1p4k` → 过滤含坏帧的片段（`bad` 是 1.2 的检测失败帧、镜头切换检测（例如相邻帧直方图差突变）与“低头看稿”（人脸 pitch 角超过阈值，可用 InsightFace 的 `face.pose`）的并集）→ `silence_candidates` → `sample_silence_to_ratio`。Silero VAD 仓库见 [snakers4/silero-vad](https://github.com/snakers4/silero-vad)，上面的函数名与参数来自它 README 的用法。

### 4.4 Step 1.4：音画偏移校验（±40 ms）与离线预缓存

**偏移过滤。** 25 fps 时一帧是 40 ms；偏移超过 40 ms 的片段会让模型学到“嘴比声音慢半拍”，口型同步指标一定变差。做法：对每个切片用 SyncNet 估计偏移，$$\lvert\delta\rvert>40$$ ms 的丢弃或整体平移后重切。[syncnet_python](https://github.com/joonson/syncnet_python) 的 `run_pipeline.py` + `run_syncnet.py` 给出每段的 AV offset（单位是帧）与置信度；整段统一偏移（例如开头拍手校准）可以先用 ffmpeg 的 `-itsoffset` 修掉，再做逐段过滤。第 9 节的脚本用“音频能量 vs 嘴部开合”互相关加抛物线插值演示了过滤逻辑：真实偏移 ±20 ms 被保留，+80 ms 与 −120 ms 被丢弃。

**为什么必须离线预缓存。** 视频 DiT 微调时，VAE Encoder 与语音编码器**全程冻结**，且每个 step 的输入都是固定的原始数据。如果训练时在线编码：

- 每个 step 都要把 $$1+4k$$ 帧像素过一遍因果 3D VAE，占用显存（像素张量 + 激活）和计算；
- 语音编码器（Wav2Vec2 / Mimi）也要常驻显存；
- 数据加载要解码视频，CPU 成为瓶颈。

离线缓存之后，训练只读 `latent` 与 `audio_feat`，像素张量、VAE Encoder 与语音编码器都不用常驻。**估算**（依赖具体模型与分辨率，不是实测）：显存可省 30–40%，数据加载从解码视频变成读 `.safetensors`，吞吐可翻倍量级。代价是缓存占用磁盘，且**不能再对像素做在线增广**（水平翻转要在缓存前决定，或缓存翻转后的副本）；颜色增广可以通过缓存 1–2 份不同曝光的编码来近似。

缓存的标准数据结构：

```python
# cache_clip.py ——（骨架）把一个 1+4k 切片编码成训练张量
import torch, json
from safetensors.torch import save_file

@torch.no_grad()
def encode_clip(frames_u8, wav16k, vae, audio_enc, k):
    """frames_u8: (1+4k, H, W, 3) uint8；wav16k: (N,) float32，对应同一时间窗。
    vae.encode：Wan 2.1 因果 3D VAE，(1+4k) 帧 -> (16, 1+k, H/8, W/8)；
    audio_enc：Wav2Vec2（50 Hz）或 Mimi（12.5 Hz），再重采样到每个 latent 帧一个条件窗口。"""
    x = frames_u8.permute(3, 0, 1, 2).float().div(127.5).sub(1)[None]       # (1, 3, T, H, W) in [-1, 1]
    latent = vae.encode(x).squeeze(0).to(torch.bfloat16)                      # (16, 1+k, h, w)
    feat = audio_enc(wav16k[None]).squeeze(0)                                 # (T_a, d_a)
    audio = resample_to_latent_frames(feat, n_latent=1 + k).to(torch.bfloat16)  # (1+k, d_a) 或带窗口
    return latent, audio

def save_clip(path, latent, audio, meta):
    save_file({"latent": latent.contiguous(), "audio_feat": audio.contiguous()}, path,
              metadata={k_: json.dumps(v) for k_, v in meta.items()})
    # meta: {"t0_frame": 12345, "kind": "speech"|"silence", "split": "train"|"test", "offset_ms": 12.0}

def save_ref_bank(path, ref_frames_u8, times, vae):
    """参考帧库：训练集里均匀抽取的单帧（每 2–3 秒一帧），编码为 (N, 16, 1, h, w)；
    times 记录每帧的时间（秒），采样参考帧时用来排除“同一时间段”。"""
    lat = torch.stack([vae.encode(f.permute(2, 0, 1)[None, :, None].float().div(127.5).sub(1)).squeeze(0)
                       for f in ref_frames_u8]).to(torch.bfloat16)
    save_file({"ref_latent": lat, "times": torch.tensor(times)}, path)
```

最终的目录：

```text
cache/
  split.json               # {"train": [...clip ids], "test": [...], "block_s": 30, "guard_s": 1.0}
  ref_bank.safetensors     # ref_latent: (N, 16, 1, h, w), times: (N,)   —— 只含训练时间段
  clips/clip_000001.safetensors
        latent:     (16, 1+k, h, w)  bf16
        audio_feat: (1+k, d_a)       bf16    # 与 latent 帧对齐
        metadata:   t0_frame, kind, offset_ms
```

注意：**参考图 latent 不存在每个切片里**，而是单独的参考帧库，训练时再按时间段随机抽取（第 5.2 节）。如果把参考帧固定为切片自己的首帧，模型就会把“当前画面”当捷径，既学不到身份也记住了背景和起始姿态。

## 5. 阶段 2：双向音频驱动教师的专属微调

教师是多步（30–50 步）、双向注意力的音频驱动视频 DiT。它不受实时约束，可以放心用标准的 Flow Matching 损失（[Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)）。

### 5.1 为什么不能“所有线性层统一 rank”：分层 LoRA 注入

[上一篇第 4.1 节](/deep-learning/personal-avatar-finetuning/#41-动态身份落在网络的哪些层)把动态身份映射到了不同模块。落到代码上，三类习惯对学习信号的需求不同：

- **Audio Cross-Attn** 决定“同一段声音映射成多大的嘴型、提前多少帧”，是最需要向目标说话人偏移的部分，值得高秩；
- **空间 Self-Attn / FFN** 容量大、最容易背下训练背景，要用中秩并降低学习率；
- **时间 Self-Attn** 管头动与眨眼的节奏，是低维习惯，低秩足矣。

统一 rank 的问题：要么对时间层过度参数化而过拟合，要么对 Audio Cross-Attn 容量不足。用 [PEFT](https://github.com/huggingface/peft) 的 `rank_pattern` / `alpha_pattern`（键是模块名正则）可以按名字一次配好。以 [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) 里 Wan 的 `DiTBlock` 为例，它的模块名是 `self_attn.{q,k,v,o}`、`cross_attn.{q,k,v,o}`（文本交叉注意力）、`ffn.0` / `ffn.2`（`diffsynth/models/wan_video_dit.py`）。**音频驱动底座往往在此基础上新增了音频注入模块（名字因项目而异，如 LiveTalk 的 `model/wan_video_dit_omniavatar.py`），训练前务必先打印 `named_modules()` 再写正则，不要照抄下面的名字。**

```python
import re, torch.nn as nn
from peft import LoraConfig, get_peft_model

def list_linear_names(model):                       # 第一步：永远先看名字
    return [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]

# 第二步：用正则把线性层分到三组（下面的模式是示例，请按底座实际名字调整）
GROUPS = {
    "audio":    r".*\.(audio_cross_attn|audio_attn|audio_injector)\.(q|k|v|o)$",
    "spatial":  r".*\.(self_attn\.(q|k|v|o)|ffn\.(0|2))$",   # 空间/3D 自注意力 + FFN
    "temporal": r".*\.temporal_attn\.(q|k|v|o)$",           # 若底座把时间注意力单独拆出
}
RANK = {"audio": 32, "spatial": 16, "temporal": 8}          # 经验起点
ALPHA = {"audio": 32, "spatial": 16, "temporal": 8}         # alpha = rank，缩放 1.0

def build_hier_lora(model):
    target, rank_pattern, alpha_pattern = [], {}, {}
    for name in list_linear_names(model):
        for g, pat in GROUPS.items():                       # 先匹配到的组优先
            if re.fullmatch(pat, name):
                target.append(name); rank_pattern[name] = RANK[g]; alpha_pattern[name] = ALPHA[g]
                break
    assert target, "没有匹配到任何层：请检查 GROUPS 正则与模型模块名"
    cfg = LoraConfig(r=8, lora_alpha=8, target_modules=target,
                     rank_pattern=rank_pattern, alpha_pattern=alpha_pattern, lora_dropout=0.0)
    return get_peft_model(model, cfg)
```

PEFT 的 `rank_pattern` 的键允许是模块名（或正则）；这里把完整模块名逐个列出，最不容易写错。如果底座没有把时间注意力（见[视频生成基础篇第 4.4 节](/deep-learning/video-diffusion-basics/#44-时空分解注意力与全-3d-注意力)）单独成模块（Wan 2.1 的 3D 注意力是时空联合的），`temporal` 组会为空，这时合并为“联合自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）”一组即可。**不同组用不同学习率**：用优化器的参数组实现，音频组 `1e-4`，空间 / 时间组 `5e-5`（经验起点）：

```python
def make_optimizer(peft_model, lr_audio=1e-4, lr_other=5e-5):
    a, o = [], []
    for n, p in peft_model.named_parameters():
        if not p.requires_grad: continue
        (a if re.search(GROUPS["audio"].replace(r"\.(q|k|v|o)$", ""), n) else o).append(p)
    return torch.optim.AdamW([{"params": a, "lr": lr_audio}, {"params": o, "lr": lr_other}],
                             weight_decay=0.01, betas=(0.9, 0.999))
```

第 9 节的脚本用一个迷你视频 DiT 验证了同样的逻辑：按模块名分组注入不同秩、冻结层梯度为空、LoRA 层正常更新、合并后的前向与未合并一致（`atol=1e-5`）。

### 5.2 防遗忘与防过拟合的代码实现

**① 跨时段随机参考帧 + 通用正则混训。** 训练时参考帧**不取当前切片**，而从参考帧库里取与当前切片**时间距离足够远**的一帧（建议 ≥ 20 s，且不同光线 / 姿态）。这强迫模型依靠参考图读取**身份**，而不是背当前背景和起始姿态；同时每个 batch 按比例 $$\beta$$ 混入通用说话人样本（起点 20–30%，经验起点）防遗忘：

```python
import glob, json, random, torch
from safetensors import safe_open
from safetensors.torch import load_file

class SpeakerDataset(torch.utils.data.Dataset):
    def __init__(self, cache_dir, split, generic_dir=None, beta=0.25, min_ref_gap_s=20.0, fps=25):
        self.ids = json.load(open(f"{cache_dir}/split.json"))[split]
        self.dir, self.beta, self.gap, self.fps = cache_dir, beta, min_ref_gap_s, fps
        rb = load_file(f"{cache_dir}/ref_bank.safetensors")
        self.ref_lat, self.ref_t = rb["ref_latent"], rb["times"]          # (N,16,1,h,w), (N,)
        self.generic = [] if generic_dir is None else sorted(glob.glob(f"{generic_dir}/*.safetensors"))

    def __getitem__(self, i):
        if self.generic and random.random() < self.beta:                  # 通用正则样本（自带自己的参考图）
            d = load_file(random.choice(self.generic))
            return d["latent"], d["audio_feat"], d["ref_latent"], torch.tensor(0)
        f = f"{self.dir}/clips/{self.ids[i]}.safetensors"
        d = load_file(f); t0 = json.loads(safe_open(f, "pt").metadata()["t0_frame"]) / self.fps
        far = (self.ref_t - t0).abs() >= self.gap                           # 不同时间段的参考帧
        j = random.choice(far.nonzero().flatten().tolist())
        return d["latent"], d["audio_feat"], self.ref_lat[j], torch.tensor(1)
```

**② 条件随机 dropout：维持多条件 CFG 能力。**（CFG 见[DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)） 推理时用无分类器引导（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)的条件接口），需要网络同时见过“有 / 无音频”“有 / 无参考”。训练时独立地随机置空：

```python
def apply_cond_dropout(audio, ref, p_audio=0.1, p_ref=0.05, p_both=0.05):
    """audio: (B, T, d_a)；ref: (B, 16, 1, h, w)。返回新条件与 mask（用于多条件 CFG：
    eps = eps_u + w_a (eps_a - eps_u) + w_r (eps_r - eps_u) 之类的分解）。"""
    B = audio.shape[0]; u = torch.rand(B)
    drop_a = (u < p_audio) | (u > 1 - p_both)
    drop_r = ((u >= p_audio) & (u < p_audio + p_ref)) | (u > 1 - p_both)
    audio = torch.where(drop_a[:, None, None], torch.zeros_like(audio), audio)
    ref = torch.where(drop_r[:, None, None, None, None], torch.zeros_like(ref), ref)
    return audio, ref
```

三个概率是经验起点：太高会让音频接口学不扎实、口型变弱，太低则无法做 CFG 或让单个条件缺失时崩溃。

**③ 冻结 VAE 与音频编码器。** 缓存本身就保证了它们不更新；训练代码里仍应显式断言，避免有人“顺手”解冻：

```python
for m in (vae, audio_enc):
    m.eval().requires_grad_(False)
assert all(not p.requires_grad for p in vae.parameters())
```

另外一个容易忘的细节：**音频编码器必须与底座一致**（Wav2Vec2 与 Mimi 的特征空间完全不同，不能因为“更好”就换，见[音频驱动篇第 10 节](/deep-learning/audio-driven-lipsync/#10-对个人定制数字人的工程启发)）。

### 5.3 训练循环骨架

```python
def train_teacher(dit, ds, steps=6000, bs=2, grad_accum=4):
    peft_dit = build_hier_lora(dit); opt = make_optimizer(peft_dit)
    dl = iter(torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, num_workers=4, drop_last=True))
    for step in range(steps):
        for _ in range(grad_accum):
            x0, a, ref, is_target = next(dl)                    # 全部是缓存好的张量
            a, ref = apply_cond_dropout(a, ref)
            eps = torch.randn_like(x0)
            t = torch.sigmoid(torch.randn(x0.shape[0]))          # logit-normal 时间步（经验选择）
            xt = (1 - t.view(-1, 1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1, 1) * eps   # t=0 数据，t=1 噪声
            v_pred = peft_dit(xt, t, audio=a, ref=ref)           # 具体签名随底座变化
            loss = ((v_pred - (eps - x0)) ** 2).mean() / grad_accum   # 标准 Flow Matching 损失
            loss.backward()
        torch.nn.utils.clip_grad_norm_(peft_dit.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if step % 500 == 0: evaluate_holdout(peft_dit)           # 第 7 节；按留出集指标选 checkpoint
```

要点：一定每隔几百步在留出集上评测，用“口型 + 身份 + 动态幅度”的组合而不是训练损失选 checkpoint。DiffSynth-Studio 的 `examples/wanvideo/model_training` 目录提供了 Wan 系 LoRA 训练的完整入口，音频条件与缓存读取需要自己接线。

## 6. 阶段 3：把专属风格无损搬进 2–4 步实时学生

<figure class="paf">
<svg viewBox="0 0 1040 400" role="img" aria-label="阶段 3 两条路径">
 <text class="lbl" x="20" y="24">路径 1　合并专属教师 LoRA → 轻量 Self-Forcing + DMD + 真值锚定（上限最高）</text>
 <rect class="io" x="20" y="40" width="150" height="66" rx="8"/><text class="lbl" x="95" y="68" text-anchor="middle">专属教师 LoRA</text><text class="xs" x="95" y="88" text-anchor="middle">merge_and_unload()</text>
 <path class="arr" d="M170 73 H206" marker-end="url(#pd-ah)"/>
 <rect class="blue" x="210" y="40" width="190" height="66" rx="8"/><text class="lbl" x="305" y="66" text-anchor="middle">DMD real score</text><text class="xs" x="305" y="86" text-anchor="middle">合并后的专属教师（冻结）</text>
 <path class="arr" d="M400 73 H436" marker-end="url(#pd-ah)"/>
 <rect class="warm" x="440" y="40" width="250" height="66" rx="8"/><text class="lbl" x="565" y="66" text-anchor="middle">通用学生 + 专属 LoRA（或全参）</text><text class="xs" x="565" y="86" text-anchor="middle">Self-Forcing rollout + DMD 损失</text>
 <path class="arr" d="M690 73 H726" marker-end="url(#pd-ah)"/>
 <rect class="green" x="730" y="40" width="170" height="66" rx="8"/><text class="lbl" x="815" y="66" text-anchor="middle">专属 2–4 步学生</text><text class="xs" x="815" y="86" text-anchor="middle">数百–数千步（估算）</text>
 <rect class="violet" x="440" y="124" width="250" height="40" rx="8"/><text class="sm" x="565" y="149" text-anchor="middle">真值锚定：真实帧回归 + 运动差分</text>
 <path class="arr v" d="M565 124 V108" marker-end="url(#pd-ah-v)"/>
 <text class="lbl" x="20" y="214">路径 2　跳过教师，直接在学生上做蒸馏兼容微调（成本最低）</text>
 <rect class="io" x="20" y="230" width="150" height="66" rx="8"/><text class="lbl" x="95" y="258" text-anchor="middle">真实切片缓存</text><text class="xs" x="95" y="278" text-anchor="middle">+ 冻结旧学生 rollout</text>
 <path class="arr" d="M170 263 H206" marker-end="url(#pd-ah)"/>
 <rect class="warm" x="210" y="230" width="300" height="66" rx="8"/><text class="lbl" x="360" y="256" text-anchor="middle">学生 LoRA：保持 DMD / GAN 目标形状</text><text class="xs" x="360" y="276" text-anchor="middle">GAN 判别真实说话人切片；冻结旧学生做分布锚定</text>
 <path class="arr" d="M510 263 H546" marker-end="url(#pd-ah)"/>
 <rect class="green" x="550" y="230" width="170" height="66" rx="8"/><text class="lbl" x="635" y="256" text-anchor="middle">专属 2–4 步学生</text><text class="xs" x="635" y="276" text-anchor="middle">可热插拔，上限需实测</text>
 <rect class="red" x="20" y="326" width="1000" height="56" rx="8"/>
 <text class="lbl" x="520" y="350" text-anchor="middle">两条路径共同的禁区：对学生只用随机时间步的 Flow Matching MSE</text>
 <text class="xs" x="520" y="370" text-anchor="middle">最优解是条件期望，2–4 步没有后续步骤补细节 → 发糊、动作变僵、Dynamic Collapse</text>
</svg>
<figcaption><b>图 3　阶段 3 的两条落地路径。</b> 路径 1 把专属教师当作 DMD 的 real score，学生从通用学生起步，只需数百到数千步对齐分布，同时用真实帧对做真值锚定；路径 2 省掉教师，但必须保留蒸馏形状的损失。红框是共同禁区。</figcaption>
</figure>

### 6.1 路径 1（上限最高）：合并教师 LoRA → 轻量 Self-Forcing + DMD + 真值锚定

**为什么便宜。** 底座学生已经会流式生成（块因果、滚动 KV Cache），不需要再从头跑几万步 ODE 初始化和 DMD。专属化只要把“学生的输出分布”对齐到“专属教师的分布”：学生从通用学生权重起步，DMD 的 real score 换成合并了专属 LoRA 的教师，数百到数千步（**估算**，没有公开论文对音频驱动视频做过这个量级的验证）。

**合并教师 LoRA。** 蒸馏时教师只做前向，合并后推理更快，也避免双份参数：

```python
teacher = build_hier_lora(load_bidirectional_teacher())       # 加载阶段 2 训练好的 LoRA
teacher.load_adapter("runs/teacher_lora", adapter_name="spk")
teacher = teacher.merge_and_unload().eval().requires_grad_(False)   # PEFT：权重并入基座
```

**真值锚定防 Dynamic Collapse。** 纯 DMD 只约束“学生样本分布像教师”，说话人数据只有几十分钟，学生容易走向“嘴动幅度小、表情少”的模式崩塌（[音频驱动篇第 9.4 节](/deep-learning/audio-driven-lipsync/#94-dynamic-collapse为什么蒸馏后嘴型和动作变小)）。数据里有真实的（音频, 帧）对，可以直接当锚：对真实 latent 加到学生的某个推理时间步 $$t_k$$ 上，要求学生一步去噪回真值，并额外约束帧间运动差分：

$$
\mathcal L_{\text{anchor}}=\big\|\hat x_0-x_0\big\|_2^2+\lambda_m\big\|\Delta_t\hat x_0-\Delta_t x_0\big\|_2^2,\quad \hat x_0=x_{t_k}-t_k\,G_\phi(x_{t_k},t_k,a) \qquad(2)
$$

<span id="eq-2"></span>

其中 $$\Delta_t$$ 表示沿 latent 时间轴的一阶差分，第二项直接惩罚“运动被压平”。回归项自身会带来模糊倾向，所以权重必须小（经验起点 $$\lambda_{\text{gt}}=0.1$$–$$0.25$$），并且只在学生**自己的推理时间步** $$t_k\in\{1.0, 0.75, 0.5, 0.25\}$$ 上评估，这样不会像“随机时间步 FM”那样破坏学生轨迹。总损失（与[上一篇式 (6)](/deep-learning/personal-avatar-finetuning/#44-策略-在学生上直接做蒸馏兼容微调)同构）：

$$
\mathcal L_{\text{path1}}=\mathcal L_{\text{DMD}}^{\text{real = 专属教师}}+\lambda_{\text{gt}}\,\mathcal L_{\text{anchor}} \qquad(3)
$$

<span id="eq-3"></span>

骨架（参照 [Self-Forcing](https://github.com/guandeh17/Self-Forcing) 的 `trainer/distillation.py` 与 `model/dmd.py` 的结构；下面的函数名是本文自拟，需要对照仓库接线）：

```python
def student_step(student, fake_score, teacher, batch, lam_gt=0.15, lam_m=1.0):
    x0, a, ref = batch["latent"], batch["audio_feat"], batch["ref_latent"]

    # (A) Self-Forcing rollout：学生用自己的 KV Cache 按块自回归生成，得到自己的样本分布
    x_gen = student.rollout(a, ref, steps=4)                     # (B, 16, 1+k, h, w)，带梯度
    # (B) DMD 生成器损失：real score 来自合并后的专属教师，fake score 来自“跟踪学生分布”的网络
    loss_dmd = dmd_generator_loss(x_gen, real_score=teacher, fake_score=fake_score, audio=a, ref=ref)

    # (C) 真值锚定：在学生自己的推理时间步上，把真实 latent 加噪后一步还原
    tk = random.choice([1.0, 0.75, 0.5, 0.25]); eps = torch.randn_like(x0)
    xt = (1 - tk) * x0 + tk * eps
    x0_hat = xt - tk * student.velocity(xt, tk, a, ref)
    d = lambda z: z[:, :, 1:] - z[:, :, :-1]
    loss_anchor = F.mse_loss(x0_hat, x0) + lam_m * F.mse_loss(d(x0_hat), d(x0))

    return loss_dmd + lam_gt * loss_anchor
# fake_score 的更新与 Self-Forcing 的 DMD 训练一致：每若干步用“学生样本”的去噪损失更新一次
```

**GAN 项（见[GAN 篇第 3 节](/deep-learning/generative-models-2-gan/#3-gan-原理和推导)）可选。** 若专属教师本身有残余伪影，可用 `model/gan.py` 一类的判别器，判别“真实说话人切片 vs 学生样本”，权重很小；是否需要用阶段 4 的指标判断。

### 6.2 路径 2（成本最低）：跳过教师，直接在 2–4 步学生上做蒸馏兼容微调

没有教师微调预算时，可以直接给学生加 LoRA。关键是**哪些损失必须保留**：

| 损失项 | 是否必须 | 原因 |
|---|---|---|
| 随机时间步的 Flow Matching MSE | **禁止单独使用** | 最优解是条件期望，少步学生无后续步骤补细节，发糊且变僵 [[7]](#ref-7) |
| DMD（real = 通用教师，或专属教师） | 必须（至少一项分布匹配） | 保持“样本分布匹配”的目标形状，是少步能力的来源 |
| 真值锚定（式 (2)，仅在学生推理时间步上） | 强烈建议 | 说话人真值运动是唯一的“专属信息”，防 Dynamic Collapse |
| GAN / 冻结旧学生分布锚定 | 二选一（建议至少一项） | Uni-DAD 的单阶段适配用多头 GAN 约束目标域真实感 [[8]](#ref-8)；冻结旧学生的 DMD 项（让专属学生与旧学生的分布不要偏离太远）等价于 PSO 的“参考样本” [[7]](#ref-7) |
| 低秩 + 只调 Audio Cross-Attn 与少数空间层 | 必须 | LoRA 学得少忘得少；冻结其余层保住通用能力 |

代码上，路径 2 与路径 1 的差别只有两处：**real score 由谁提供**（路径 2 可以仍用通用教师，让专属信息只来自真值锚定和 GAN，这样更省但上限更低）和**可训练参数**（只给学生挂 LoRA、不动其余权重）：

```python
student_lora = build_hier_lora(student, groups={"audio", "spatial"})      # 不给时间层，保守
loss = (dmd_generator_loss(x_gen, real_score=generic_teacher, fake_score=fake, audio=a, ref=ref)
        + lam_gan * gan_generator_loss(disc, x_gen, real=x0)
        + lam_gt * loss_anchor
        + lam_keep * keep_loss(student_lora, frozen_student, generic_batch))   # 通用样本上与冻结学生一致
```

**公开验证的边界。** PSO 与 Uni-DAD 都只在图像生成上验证；把它们搬到音频驱动视频是设计推断。迭代阶段可以用路径 2 做快速增量，主线仍建议先走路径 1。

### 6.3 超参起点配置表

下表全部是**经验起点 / 估算**，需要按数据量（10 分钟与 60 分钟差别很大）与留出集结果调整：

| 阶段 | 项 | 起点 | 说明 |
|---|---|---|---|
| 教师 | LoRA 秩 audio / spatial / temporal | 32 / 16 / 8 | 数据少于 15 分钟时整体减半 |
| 教师 | 学习率 audio / 其余 | 1e-4 / 5e-5 | AdamW，余弦衰减，warmup 100 步 |
| 教师 | 有效 batch | 8（`bs=2`×累积 4） | 视显存而定 |
| 教师 | 步数 | 3000–8000 | 按留出集早停，不按训练损失 |
| 教师 | 通用样本比例 $$\beta$$ | 0.2–0.3 | 防遗忘 |
| 教师 | 条件 dropout（音频 / 参考 / 同时） | 0.10 / 0.05 / 0.05 | 保持多条件 CFG |
| 学生（路径 1） | 步数 | 数百到数千 | 估算；从通用学生起步 |
| 学生（路径 1） | $$\lambda_{\text{gt}}$$，$$\lambda_m$$ | 0.1–0.25，1.0 | 太大回归模糊，太小防不住坍缩 |
| 学生（路径 1） | 学习率 | 1e-5（全参）/ 5e-5（LoRA） | fake score 学习率通常更大 |
| 学生（路径 2） | LoRA 秩 audio / spatial | 16 / 8 | 不加时间层 |
| 学生（路径 2） | $$\lambda_{\text{gan}}$$，$$\lambda_{\text{keep}}$$ | 0.05–0.1，1.0 | 需在留出集上调 |
| 缓存 | 切片长度 $$k$$ | 16–24（即 65–97 帧） | 对应 2.6–3.9 s |
| 缓存 | 静音占比 $$\rho_{\text{sil}}$$ | 0.15–0.20 | 见第 4.3 节 |
| 缓存 | 参考帧最小时间间隔 | ≥ 20 s | 防背背景 |

训练资源方面的粗略判断（**估算，未实测**）：教师 LoRA 在 48–80GB 训练卡上训练，路径 1 的蒸馏阶段需要同时放教师、学生、fake score，要 80GB 级卡或多卡；最终学生推理才进入 16GB 消费级 GPU 的预算（量化与 CUDA Graph 见[高效推理篇](/deep-learning/efficient-inference/)）。

## 7. 阶段 4：自动化留出集评测

### 7.1 严格按时间段切分留出集

**绝不能把同一句话的前半句放训练集、后半句放验证集。** 相邻帧几乎相同，按帧或按随机切片划分会泄漏，高估泛化。做法：把整段视频的时间轴切成固定长度的**时间块**（例如 30 s），每 10 个块取 1 个整块作为留出集；训练切片必须完全落在训练块内并且离留出块至少 1 s（guard），跨边界的切片整体丢弃：

```python
def holdout_blocks(n_frames, fps=25, block_s=30, every=10, guard_s=1.0):
    B = block_s * fps
    held = [(j*B, (j+1)*B) for j in range(n_frames // B) if j % every == every - 1]
    return held, int(guard_s * fps)

def split_clips(clips, held, guard):
    train, test = [], []
    for c in clips:
        overlap = any(c[0] < h[1] and c[1] > h[0] for h in held)
        near    = any(c[0] < h[1] + guard and c[1] > h[0] - guard for h in held)
        if overlap:
            if any(h[0] <= c[0] and c[1] <= h[1] for h in held): test.append(c)   # 完全在块内才算留出
        elif not near:
            train.append(c)                                                         # 其余（跨界/贴边）丢弃
    return train, test
```

留出集除了本说话人的未见时段，还应包含：**未见音素 / 新词**（念一段新文本；音素见[音频驱动篇第 3.4 节](/deep-learning/audio-driven-lipsync/#34-音素视素与协同发音)）、**别人的声音**（TTS 或其他录音）、**静音与倾听段**（采样配比同样是 15–20%）。参考帧在评测时从训练时段取，**不得来自留出块**。

### 7.2 四类指标的脚本骨架

**(1) 口型同步：LSE-D / LSE-C。** 用 SyncNet 在生成视频上滑窗搜索偏移，LSE-D 是最佳偏移处的最小音画特征距离（越低越好），LSE-C 是置信度（越高越好）。直接调用 [syncnet_python](https://github.com/joonson/syncnet_python) 的 `run_pipeline.py` → `run_syncnet.py`（README 示例输出里有 `AV offset`、`Min dist`、`Confidence`），或用 [LatentSync](https://github.com/bytedance/LatentSync) 评测目录的 `eval/eval_sync_conf.py`。同步指标只用来**筛错位**，不能当自然度指标。

**(2) 身份相似度：ArcFace CSIM。** CSIM 的定义见[数字人基础篇第 9.2 节](/deep-learning/talking-head-basics/#92-身份csim)。

```python
import numpy as np
from insightface.app import FaceAnalysis
app = FaceAnalysis(); app.prepare(ctx_id=0, det_size=(640, 640))

def face_embed(img_bgr):
    f = app.get(img_bgr)
    return None if not f else max(f, key=lambda x: x.bbox[2]-x.bbox[0]).normed_embedding   # 512 维，已归一化

def csim(gen_frames, real_frames):
    g = [e for e in map(face_embed, gen_frames) if e is not None]
    r = [e for e in map(face_embed, real_frames) if e is not None]
    return float(np.mean([np.dot(a, b) for a in g for b in r]))        # 余弦相似度
```

**(3) 动态幅度：检测 Dynamic Collapse。** 对留出集的**真实视频**与**生成视频**分别提取嘴部开合、表情关键点方差、头姿角速度，比较分布。InsightFace 的 `buffalo_l` 带 3D 68 点关键点与头姿估计（`face.landmark_3d_68`、`face.pose`）：

```python
def mouth_open(lm68):                       # 内唇上下点 62、66，除以双眼外角距离做尺度归一
    return np.linalg.norm(lm68[62] - lm68[66]) / np.linalg.norm(lm68[36] - lm68[45])

def motion_stats(frames, fps=25):
    mo, pose = [], []
    for fr in frames:
        f = app.get(fr)
        if f: f = f[0]; mo.append(mouth_open(f.landmark_3d_68)); pose.append(f.pose)   # pose: pitch,yaw,roll
    mo, pose = np.array(mo), np.array(pose)
    return {"mouth_std": mo.std(), "mouth_p95": np.percentile(mo, 95),
            "head_omega": np.abs(np.diff(pose, axis=0)).mean() * fps,                 # 度/秒
            "silence_mouth": None}          # 在静音帧上单独计算 mo.mean()，应接近 0

def dyn_ratio(gen, real):                   # 与上一篇式 (9) 同款“归一化”：生成/真实 的幅度比
    return {k: gen[k] / real[k] for k in ("mouth_std", "mouth_p95", "head_omega")}
```

幅度比显著小于 1 说明动作被压平（Dynamic Collapse），显著大于 1 说明抖动或夸张。

**(4) 参考帧跨时段一致性。** 同一段留出音频，分别用训练集中 $$M$$ 个**不同时间段**（不同光线、姿态）的参考帧各生成一次，汇总各项指标的跨参考离散度：

```python
def ref_consistency(gen_fn, audio, refs, real_frames):
    """gen_fn(audio, ref) -> frames。refs: M 个来自不同时间段的参考帧。"""
    outs = [gen_fn(audio, r) for r in refs]
    cs  = [csim(o, real_frames) for o in outs]
    pair = [csim(a, b) for i, a in enumerate(outs) for j, b in enumerate(outs) if i < j]
    return {"csim_range": max(cs) - min(cs), "csim_pairwise": float(np.mean(pair))}
```

如果换参考帧后结果差别很大（`csim_range` 大、`csim_pairwise` 低），说明模型依赖参考帧里的背景或姿态，而没有把身份压进权重也没有学会读取参考图。

### 7.3 判据表：看到什么组合说明什么

下表阈值写成“方向 + 相对基线”，具体数值要用通用模型与真实视频的数字当基线（不同底座差异很大，下表没有硬数字）：

| 症状组合（留出集 vs 训练集 / 基线） | 诊断 | 处理 |
|---|---|---|
| 训练集 LSE-C 很高，**留出集 LSE-C 明显下降**；留出集 CSIM 正常；未见音素尤其差 | **过拟合训练台词** | 降秩、早停、加音频增广与通用混训、增加音素均衡文本 |
| 留出集 CSIM 下降，换背景 / 光线更糟；`csim_range` 大 | **背背景 / 依赖固定参考** | 加强跨时段参考帧、背景增广、降低空间组学习率 |
| LSE-C 正常，CSIM 正常，但**动态幅度比 < 1**（嘴部 std、头角速度偏小），静音段嘴部也偏小 | **变僵 / Dynamic Collapse** | 提高真值锚定与运动差分项、降低 LoRA 学习率，路径 2 加冻结学生锚定 |
| **LSE-D 升高、LSE-C 降低**，同时训练 / 留出一致变差；片段偏移估计分布变宽 | **音画漂移（数据问题）** | 回到阶段 1.1 / 1.4：检查 CFR、整体偏移、±40 ms 过滤 |
| 动态幅度比 > 1，头姿角速度尖峰多 | 抖动 / 过夸张 | 检查裁剪 EMA（1.2）、降低 $$\lambda_m$$、降低音频组学习率 |
| 静音段嘴部幅度明显 > 0 | 倾听状态没学到 | 检查静音配比与静音段是否被误切成说话 |
| 对 TTS / 别人的声音口型怪，对本人声音却好 | **遗忘 / 音频分支被个人声音带偏** | 提高通用样本比例，降低 audio 组秩 |

## 8. 开源工具与训练框架速查表

下表每个链接都用 HTTP 请求确认可访问；“负责的环节”里提到的文件名来自仓库文件树。

| 工具 | 链接 | 负责的环节 |
|---|---|---|
| FFmpeg | [FFmpeg/FFmpeg](https://github.com/FFmpeg/FFmpeg) | 1.1 VFR→CFR、重采样、`loudnorm` 响度归一、`ffprobe` 检查 |
| Silero VAD | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | 1.3 `get_speech_timestamps` 切说话 / 静音 |
| InsightFace | [deepinsight/insightface](https://github.com/deepinsight/insightface) | 1.2 人脸检测与头姿、阶段 4 的 ArcFace CSIM 与关键点 |
| MediaPipe | [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) | 1.2 人脸检测的备选 |
| SyncNet（syncnet_python） | [joonson/syncnet_python](https://github.com/joonson/syncnet_python) | 1.4 偏移估计、阶段 4 的 LSE-D / LSE-C |
| LatentSync | [bytedance/LatentSync](https://github.com/bytedance/LatentSync) | 评测目录 `eval/eval_sync_conf.py` 等；口型同步评测实现的参考 |
| Wav2Vec 2.0（Transformers） | [模型文档](https://huggingface.co/docs/transformers/model_doc/wav2vec2) | 1.4 连续语音特征离线缓存 |
| Mimi / Moshi | [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi) | 1.4 离散语音 token（AURA 使用） |
| safetensors | [huggingface/safetensors](https://github.com/huggingface/safetensors) | 1.4 缓存切片格式 |
| Wan 2.1 | [Wan-Video/Wan2.1](https://github.com/Wan-Video/Wan2.1) | 因果 3D VAE + 视频 DiT 底座（阶段 1 编码、阶段 2 教师） |
| DiffSynth-Studio | [modelscope/DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) | 阶段 2 Wan 系 LoRA 训练入口（`examples/wanvideo/model_training`）与低显存推理 |
| PEFT | [huggingface/peft](https://github.com/huggingface/peft) | 阶段 2 `rank_pattern` / `alpha_pattern` 分层 LoRA、`merge_and_unload` |
| Self-Forcing | [guandeh17/Self-Forcing](https://github.com/guandeh17/Self-Forcing) | 阶段 3 `model/dmd.py`、`trainer/distillation.py`、`model/gan.py`、`model/ode_regression.py` |
| AURA | [kyutai-labs/aura](https://github.com/kyutai-labs/aura) | 实时音频驱动因果学生的参考实现（`aura/kv_cache.py`、`aura/audio.py`）；权重非商用 |
| LiveTalk | [GAIR-NLP/LiveTalk](https://github.com/GAIR-NLP/LiveTalk) | 音频驱动的 ODE → DMD 蒸馏实例（`configs/ode.yaml`、`configs/dmd.yaml`、`configs/merge_lora_1B.yaml`） |
| SoulX-FlashHead | [Soul-AILab/SoulX-FlashHead](https://github.com/Soul-AILab/SoulX-FlashHead) | 1.3B 实时数字人参考 |
| Live Avatar | [Alibaba-Quark/LiveAvatar](https://github.com/Alibaba-Quark/LiveAvatar) | 14B 流式数字人参考 |

## 9. CPU 验证实验：切片器与分层 LoRA 注入器

脚本 `code/avatar/pipeline_preprocess_sim.py`（仓库根目录运行 `python code/avatar/pipeline_preprocess_sim.py`，约 2 秒，不装额外包，不训练大模型）验证两块核心工具逻辑。

### 9.1 VAD 切片 + 配比 + 留出集 + 参考帧

在一段 10 分钟的合成长视频（说话段与静音段交替、混入 6 段“坏帧”）上：

- 能量 VAD（Silero 的替身，逻辑相同）对真值的帧级 IoU 为 0.969；
- 所有切片长度严格满足 $$1+4k$$、不含坏帧；121 个说话片段 + 54 个静音片段，静音占比 0.176（目标 0.15–0.20）；
- 按 30 s 时间块留出 10%：训练 155 个切片 / 留出 17 个，3 个跨界切片被丢弃，**训练与留出零时间重叠**，最小间隔 4.0 s；
- 跨时段参考帧：与所属切片的时间距离最小 22.0 s、中位数 175.4 s，且没有一帧来自留出块；
- 裁剪框 EMA：逐帧抖动由 2.98 px 降至 0.33 px；
- ±40 ms 偏移过滤：真实偏移 0 / +20 ms 被保留（估计 +1 / +22 ms），+80 ms 与 −120 ms 被丢弃（估计 +81 / −119 ms）。

### 9.2 分层 LoRA 注入器

在一个迷你视频 DiT（3 个块；每块含空间注意力、时间注意力、音频交叉注意力、FFN）上，用正则按模块名分成三组注入不同的秩（音频 16、时间 4、空间 8）：

| 组 | 秩 | LoRA 参数量 | 占 LoRA 总量 |
|---|---|---|---|
| L-audio | 16 | 16896 | 40.0% |
| L-spatial | 8 | 20736 | 49.1% |
| L-temporal | 4 | 4608 | 10.9% |

LoRA 总量为基座参数的 30.6%（玩具模型很小，真实模型通常是 1% 量级）。冻结层的梯度全为空；初始时 $$B=0$$，所以只有 $$B$$ 有梯度，训练几步后 $$A$$、$$B$$ 都在更新；`merge()` 之后的前向与未合并前向的最大差异为 $$7.15\times10^{-7}$$，满足 `atol=1e-5`。

<figure class="paf">
<img src="/deep-learning/assets/avatar-data-and-finetune-pipeline/pipeline_slice_and_lora.png" alt="合成长视频的能量曲线、VAD 切片与留出块，以及分层 LoRA 参数占比">
<figcaption><b>图 4　CPU 验证图。</b> 上：合成 10 分钟视频的帧能量与红色留出时间块；中：蓝色说话切片与绿色静音切片（静音占比 17.6%），均为 1+4k 长度；下：三组 LoRA 的参数占比。全部由脚本中的断言保证。</figcaption>
</figure>

### 9.3 代码检查

脚本中的断言共覆盖：切片长度 `(b - a - 1) % 4 == 0`；坏帧为零；静音占比在 `[0.15, 0.20]`；训练与留出集区间互不相交且间隔不小于 guard；参考帧距离不小于阈值且不来自留出块；偏移过滤与真实偏移一致；冻结层 `grad is None`；LoRA 参数总数等于可训练参数总数；合并前后前向 `allclose(atol=1e-5)`。

## 10. 总结

| 阶段 | 做什么 | 关键约束 | 产物 |
|---|---|---|---|
| 1 清洗与预缓存 | CFR + 响度；EMA 裁剪；VAD 切分；±40 ms 过滤；离线编码 | 25 fps CFR、`1+4k`、静音占比 15–20%、剔除坏帧 | safetensors 切片 + 参考帧库 + 时间块划分 |
| 2 教师分层 LoRA | PEFT `rank_pattern` 分层；跨时段参考帧；条件 dropout；冻结编码器 | 先打印模块名再写正则；通用样本 20–30% | 专属教师 LoRA |
| 3 专属蒸馏 | 路径 1：合并 + Self-Forcing + DMD + 真值锚定；路径 2：学生 LoRA + DMD/GAN + 冻结锚定 | 禁止对学生只用 FM MSE；锚定只在推理时间步上 | 2–4 步专属学生 |
| 4 留出集评测 | LSE、CSIM、动态幅度、跨参考一致性 | 按时间块切分，guard ≥ 1 s | 指标表 + 判据诊断 |

## 11. 自检

1. 专属数字人与通用零样本模型的结构差异是什么？为什么说“数据决定上限”？
2. 为什么要先转 CFR 再提取音频？响度归一在管线中解决什么问题？
3. 为什么裁剪框要做 EMA？$$\alpha$$ 过大 / 过小各有什么后果？
4. 为什么静音段必须保留眨眼和轻微呼吸晃动，却要剔除镜头切换和低头看稿？
5. 为什么切片长度必须是 $$1+4k$$？尾巴不足怎么处理？
6. 离线预缓存省了什么？它让哪些训练技巧变得不可用？
7. 为什么不用统一 rank 的 LoRA？三组分别放在哪些模块、秩的相对大小是什么？
8. 跨时段随机参考帧防的是什么？为什么参考帧不能取切片自己的首帧？
9. 为什么要对音频条件做 dropout？
10. 路径 1 为什么只要数百到数千步？真值锚定为什么只在学生的推理时间步上做？
11. 路径 2 里哪些损失不能省？
12. 为什么留出集必须按时间块切分？看到“训练 LSE-C 高、留出 LSE-C 低”应判断什么？

<details markdown="1">
<summary>参考答案</summary>

1. 结构完全一致（VAE、DiT、音频接口、蒸馏配方），差异只在权重：专属模型把特定说话人 10–60+ 分钟视频压进低秩权重。同样结构下，数据清洗质量（同步、坏帧、静音配比）对结果的影响通常比超参更大。
2. VFR 的时间戳不等间隔，按固定帧间隔取音频会越往后越漂；先转 25 fps CFR，再从原始文件提取音轨，起点一致。响度归一让不同场次的音量一致，避免音频编码器把音量差当成特征。
3. 检测框有随机抖动，逐帧重裁会让画面整体抖动，模型会误学成头部抖动；EMA（式 (1)）平滑框坐标。$$\alpha$$ 过大等于没平滑，过小则对真实的大幅度移动反应迟钝、出现拖尾。
4. 静音段是模型学习“不说话时的这个人”的来源，眨眼、呼吸与轻微点头是自然待机状态，剪掉会让倾听状态僵硬；镜头切换与低头看稿不属于这个人的待机状态，会污染分布，也会让裁剪与关键点失效。
5. 因果 3D VAE 的首帧单独成一个 latent 帧，其余每 4 帧一个 latent 帧，$$T=1+4k$$ 才能编码出整数个 latent 帧；尾巴不足时丢弃，不补帧。
6. 省掉训练时的像素张量、VAE Encoder、语音编码器的常驻与计算，并把视频解码换成读张量（估算省 30–40% 显存、吞吐翻倍量级）；代价是无法对像素做在线增广，增广要预先缓存多份。
7. 三类习惯的容量需求不同：统一 rank 要么让时间层过拟合、要么让音频层容量不足。Audio Cross-Attn 高秩、空间 Attn / FFN 中秩（低学习率）、时间 Attn 低秩；PEFT 用 `rank_pattern` / `alpha_pattern` 按模块名配置。
8. 防背背景和固定起始姿态：参考帧取自该说话人 ≥ 20 s 之外的时间段，模型只能从参考图读身份；取切片自己的首帧会让模型把当前画面当捷径。
9. 推理时的多条件 CFG 要求网络同时见过“有 / 无音频”“有 / 无参考”；训练中随机置空条件才能维持这种能力。
10. 底座学生已会流式生成，只需把分布对齐到专属教师，不必从零蒸馏；真值回归本身会让输出倾向模糊，只在学生自己的推理时间步 $$t_k$$ 上做才不破坏其轨迹，权重也要小。
11. 不能只用 FM MSE；必须保留分布匹配（DMD），建议保留真值锚定，以及 GAN 或冻结旧学生的分布锚定二选一，并只调少量层、低秩。
12. 相邻帧几乎相同，按帧或随机切片划分会泄漏、高估泛化；用时间块并留 guard。“训练高、留出低”，尤其是未见音素更差，是过拟合训练台词：降秩、早停、增加音频增广与通用混训。

</details>

## 12. 要点回顾

- **同构不同权重**：专属管线不改结构，只把说话人长视频压进低秩权重；数据质量决定上限。
- **阶段 1 的硬约束**：25 fps CFR；音频从原文件提取；裁剪框 EMA；切片长度 `1+4k`；静音 / 倾听占 15–20% 且保留自然小动作；音画偏移 ≤ 40 ms。
- **离线预缓存**：冻结的 VAE 与语音编码器不必常驻；缓存格式为 `latent`、`audio_feat`，参考帧单独成库，按时间段随机抽取。
- **分层 LoRA**：Audio Cross-Attn 高秩管口型与节奏，空间 Attn / FFN 中秩管口腔与纹理，时间 Attn 低秩管头动与眨眼；先打印模块名再写正则。
- **防遗忘与过拟合**：跨时段参考帧、通用样本 20–30%、音频 / 参考条件 dropout、冻结 VAE 与音频编码器。
- **阶段 3**：路径 1 合并教师 LoRA + 轻量 Self-Forcing + DMD + 真值锚定；路径 2 保留 DMD / GAN / 冻结锚定；两条路径都不能只用 FM MSE。
- **阶段 4**：按时间块切分留出集；四类指标——LSE-D / C、CSIM、动态幅度、跨参考一致性——组合起来才能区分过拟合、变僵与音画漂移。
- **易错点**：每帧重裁导致抖动；VFR 未转 CFR；切片不满足 `1+4k`；按帧切验证集；参考帧取自当前切片；对学生用随机时间步 FM 损失；把本文标为“经验起点”“估算”的数字当成已验证的结论。
