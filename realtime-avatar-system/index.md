---
date: 2026-12-02 15:50:00 -0800
tags: [DiT, KV Cache, Quantization, "Video & Avatar", Systems]
keywords: >-
  real-time interactive digital human, end-to-end avatar chatbot, streaming ASR LLM TTS, voice cloning, Qwen3-Omni, Moshi, Unmute, Kyutai, LiveTalk, AURA, barge-in, echo cancellation AEC, turn detection, Silero VAD, Smart Turn, WebRTC, jitter buffer, NVENC, Pipecat, LiveKit Agents, FastRTC, 16GB consumer GPU, datacenter GPU, NVFP4, FP8, CUDA Graph, torch.compile, latency budget, discrete-event simulation.
summary: >-
  实时数字人系列的收官工程篇：把前四篇拆开的流式数字人模型接成一个能说话、能被打断的端到端实时交互数字人系统。对比“级联流式（VAD → 流式 ASR → LLM → 带音色克隆的流式 TTS）”和“端到端语音大模型（Qwen-Omni、Moshi）”两条语音路线；设计待机 / 倾听 / 说话 / 打断状态机，说明视频流为什么不能停、KV Cache 怎样在静音与语音之间保持连续、Barge-in 时五个队列怎样在 150–250 ms 内一起清空；逐项手算本地单卡（16GB）、混合架构和数据中心 / 48–80GB 级服务器 GPU + WebRTC 推流三种部署的延迟与显存账，回答“放服务器是不是会增加延迟”；给出单卡实时推理清单（torch.compile、FP8 / NVFP4、CUDA Graph、双流水线）和 Phase 1–4 落地路线。附一个 CPU 几秒跑完的离散事件仿真，对比三种部署的首帧延迟、卡顿率和打断响应。
layout: note
title: "端到端实时交互数字人工程：流式对话、打断、本地与云端延迟账"
description: "Engineering an end-to-end real-time interactive digital human: cascaded streaming ASR-LLM-TTS vs speech-LM (Qwen-Omni, Moshi), idle/listening/speaking/barge-in state machine, WebRTC remote streaming latency budget for a local 16GB consumer GPU vs datacenter 48-80GB server GPUs, single-GPU inference checklist, and a CPU discrete-event latency simulation."
---

<style>
.ras{margin:1.6em 0}
.ras svg{width:100%;height:auto;display:block}
.ras img{width:100%;height:auto;display:block}
.ras figcaption{color:#667085;font-size:.9em;margin-top:.5em;line-height:1.6}
.ras svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;fill:#202124}
.ras svg .sm{font-size:11.5px;fill:#667085}
.ras svg .xs{font-size:10.5px;fill:#667085}
.ras svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#667085}
.ras svg .lbl{font-size:13px;font-weight:600}
.ras svg .box{fill:#fff;stroke:#202124;stroke-width:1.3}
.ras svg .io{fill:#f3f5f7;stroke:#667085;stroke-width:1.2}
.ras svg .blue{fill:#e6eef6;stroke:#2f5d8a;stroke-width:1.5}
.ras svg .warm{fill:#f8ece0;stroke:#b5651d;stroke-width:1.5}
.ras svg .green{fill:#e5f1e7;stroke:#3f7a4f;stroke-width:1.5}
.ras svg .violet{fill:#efe8f6;stroke:#6a4c93;stroke-width:1.5}
.ras svg .red{fill:#f9e4e1;stroke:#b3402f;stroke-width:1.5}
.ras svg .dash{stroke-dasharray:5 4}
.ras svg .arr{fill:none;stroke:#202124;stroke-width:1.4}
.ras svg .arr.a{stroke:#2f5d8a} .ras svg .arr.w{stroke:#b5651d} .ras svg .arr.g{stroke:#3f7a4f} .ras svg .arr.v{stroke:#6a4c93} .ras svg .arr.r{stroke:#b3402f}
</style>

<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
 <marker id="sh" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#202124" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="sh-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#2f5d8a" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="sh-w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b5651d" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="sh-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#3f7a4f" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="sh-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#6a4c93" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="sh-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b3402f" d="M0,0 L10,5 L0,10 z"/></marker>
</defs></svg>

# 端到端实时交互数字人工程：流式对话、打断、本地与云端延迟账

前四篇把一个“会说话的头像”拆成了零件：[快速视频扩散篇](/deep-learning/fast-video-diffusion/)讲少步因果蒸馏，[Muse 解析](/deep-learning/muse-realtime-avatar/)给出整体架构和 870 ms 的延迟账，[开源架构篇](/deep-learning/realtime-avatar-open-arch/)把 KV Cache（见[高效推理第 3 节](/deep-learning/efficient-inference/#3-kv-cache)）、参考锚点和异步流水线逐项核对，[音频驱动口型篇](/deep-learning/audio-driven-lipsync/)讲声音怎样变成嘴型。但它们回答的都是“**模型**怎样实时地生成视频”。要构建端到端实时交互数字人系统，还剩下一半问题：用户开口说话，谁来听、谁来想、谁来用目标说话人音色回答？用户中途插话怎么办？这套系统放在本地 16GB 消费级 GPU 上，还是放到数据中心 / 48–80GB 级服务器 GPU 上用 WebRTC 推流，延迟会增加多少？

本文是实时数字人系列的第 5 篇，也是收官的工程篇：把“模型”接成“系统”。主线是一张**延迟账**，所有设计选择最后都落到“这一项多花了多少毫秒、多占了多少显存”。凡是公开论文或官方文档有的数字，都标了出处；凡是我估算的，写“估算”；本文唯一的“实验”是一个 CPU 上几秒跑完的离散事件仿真，它的每个阶段耗时都是假设值，只用来看结构，不当作实测。

## 参考资料

本文主要参考 Moshi / Mimi [[1]](#ref-1)、Qwen3-Omni [[2]](#ref-2)、LiveTalk [[3]](#ref-3) 和 AURA [[4]](#ref-4) 这几个“语音侧”与“数字人侧”的公开工作，系统部分参考 WebRTC 相关 RFC [[5]](#ref-5)[[6]](#ref-6) 和 Pipecat / LiveKit / FastRTC 的公开文档 [[7]](#ref-7)；正文中用 [n] 标注具体出处。没有标出处的毫秒数都是“估算”，会在句子里写明。

- <a id="ref-1"></a>**[1] Moshi / Mimi**：Alexandre Défossez 等（Kyutai）. *Moshi: a speech-text foundation model for real-time dialogue*. 2024. [arXiv:2410.00037](https://arxiv.org/abs/2410.00037)。全双工语音大模型：同时建模用户和模型自身的两路音频流，论文给出理论延迟 160 ms、L4 上实测约 200 ms；Mimi 是 12.5 Hz 的流式语音 codec。本文用它说明路线 B 的全双工打断。Kyutai 后来的 Unmute 是另一条路线（流式 STT + 任意文本 LLM + 流式 TTS，加语义 VAD），见其[官方仓库](https://github.com/kyutai-labs/unmute)。
- <a id="ref-2"></a>**[2] Qwen-Omni**：Jin Xu 等（Qwen Team）. *Qwen2.5-Omni Technical Report*. 2025. [arXiv:2503.20215](https://arxiv.org/abs/2503.20215)；*Qwen3-Omni Technical Report*. 2025. [arXiv:2509.17765](https://arxiv.org/abs/2509.17765)。“Thinker–Talker”结构：Thinker 负责理解和生成文本，Talker 流式地生成语音 token；技术报告给出了首包音频延迟的数字。
- <a id="ref-3"></a>**[3] LiveTalk**：Ethan Chern 等. *LiveTalk: Real-Time Multimodal Interactive Video Diffusion via Improved On-Policy Distillation*. 2025. [arXiv:2512.23576](https://arxiv.org/abs/2512.23576)。把 Qwen3-Omni 的流式语音输出接到 4 步因果视频扩散上，是公开的“语音大模型 + 数字人”集成样例。
- <a id="ref-4"></a>**[4] AURA**：Nathaniel Cohen 等（Kyutai）. *AURA: AUdio-dRiven streaming Avatar*. 2026. [arXiv:2611.26540](https://arxiv.org/abs/2611.26540)。用 Mimi 语音特征驱动的流式数字人，和 Moshi / Unmute 同属 Kyutai 的语音生态。
- <a id="ref-5"></a>**[5] WebRTC 与 RTP**：*RTP: A Transport Protocol for Real-Time Applications*, [RFC 3550](https://www.rfc-editor.org/rfc/rfc3550)（RTP 时间戳、RTCP Sender Report 与 NTP 对应）；*Secure Real-time Transport Protocol (SRTP)*, [RFC 3711](https://www.rfc-editor.org/rfc/rfc3711)；*A Google Congestion Control Algorithm for Real-Time Communication*, [draft-ietf-rmcat-gcc](https://datatracker.ietf.org/doc/draft-ietf-rmcat-gcc/)。第 6 节用它们解释为什么选 WebRTC。
- <a id="ref-6"></a>**[6] Opus**：Jean-Marc Valin 等. *Definition of the Opus Audio Codec*, [RFC 6716](https://www.rfc-editor.org/rfc/rfc6716)。帧长 2.5–60 ms，WebRTC 默认 20 ms；*WebRTC 1.0: Real-Time Communication Between Browsers*, [W3C Recommendation](https://www.w3.org/TR/webrtc/)。
- <a id="ref-7"></a>**[7] 开源编排框架**：[Pipecat](https://github.com/pipecat-ai/pipecat)（含 Smart Turn 语义端点模型）、[LiveKit Agents](https://github.com/livekit/agents)、Hugging Face [FastRTC](https://github.com/gradio-app/fastrtc)；VAD：[Silero VAD](https://github.com/snakers4/silero-vad)。第 3、9 节用到它们的流水线抽象。
- <a id="ref-8"></a>**[8] 级联路线的流式组件**：CosyVoice 2（Alibaba）. [arXiv:2412.10117](https://arxiv.org/abs/2412.10117)，论文报告流式模式首包延迟约 150 ms；Whisper-Streaming（Macháček 等）. [arXiv:2307.14743](https://arxiv.org/abs/2307.14743)；[FunASR](https://github.com/modelscope/FunASR)、[Fish Speech](https://github.com/fishaudio/fish-speech)、[Chatterbox](https://github.com/resemble-ai/chatterbox)、[F5-TTS](https://github.com/SWivid/F5-TTS)。
- <a id="ref-9"></a>**[9] 推理工程**：[TensorRT](https://developer.nvidia.com/tensorrt)、[vLLM](https://github.com/vllm-project/vllm)、[SGLang](https://github.com/sgl-project/sglang) 的官方文档；PyTorch `torch.compile` 与 CUDA Graph 文档；NVIDIA Blackwell 的 FP4 / NVFP4 公开资料。前四篇的结论（Muse 870 ms、AURA 的 DiT / VAE 吞吐、14B 与 1.3B 的显存账）见[开源架构篇](/deep-learning/realtime-avatar-open-arch/)。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 一个会说话的数字人为什么不等于“TTS + 视频生成”；本文要回答的三个问题 |
| 2 | 符号约定 | 延迟项、块预算、状态、turn id |
| 3 | 两条语音侧路线与整体管线 | 级联流式（A）与端到端语音大模型（B）的结构、延迟、可控性对比 |
| 4 | 状态机：待机、倾听、说话 | 视频流为什么不能停；静音条件下 KV Cache 怎样保持连续 |
| 5 | Barge-in：150–250 ms 内停嘴 | 五个队列同步清空、KV 回滚、AEC、两级打断；最小实现与代码检查 |
| 6 | 为什么必须是 WebRTC | UDP + SRTP + RTP 时间戳；对比 WebSocket、HLS、RTMP |
| 7 | 部署拓扑与延迟账 | 全本地单卡（16GB）、混合、全服务器三种方案；远程推流额外增加多少毫秒；16GB 显存拆分 |
| 8 | CPU 仿真：首帧、卡顿与打断 | 三种部署 × 串行 / 异步 × 打断，附结果与解读 |
| 9 | 单卡实时推理工程清单 | `torch.compile`、FP8 / NVFP4、CUDA Graph、双 Stream、编排框架 |
| 10 | 从原型到上线的分阶段路线 | Phase 1–4 里程碑，串起 5 篇文章 |
| 11–13 | 总结、自检、要点回顾 | |

### 前置知识

- **端到端延迟账与视频侧的分工**：Muse 的 870 ms 里视频只占很小一部分。见 [Muse 解析第 9 节](/deep-learning/muse-realtime-avatar/#9-端到端延迟分析)，尤其是[第 9.3 节](/deep-learning/muse-realtime-avatar/#93-一个容易忽略的点视频流从来不停)（视频流从不停）。
- **流式块、滚动缓存与异步流水线**：见[开源架构篇第 6 节](/deep-learning/realtime-avatar-open-arch/#6-滚动-kv-cache-与-rope-时间位置重映射)和[第 8 节](/deep-learning/realtime-avatar-open-arch/#8-因果分块流式因果-3d-vae-与异步流水线)。
- **KV Cache 基础与量化**：见[高效推理第 3 节](/deep-learning/efficient-inference/#3-kv-cache)和[第 6 节](/deep-learning/efficient-inference/#6-量化)。
- **CUDA Graph 与 4-bit 量化感知训练**：见[快速视频扩散篇第 8 节](/deep-learning/fast-video-diffusion/#8-推理加速4-bit-量化cuda-graph-与融合-kernel)。
- **语音怎样驱动嘴型、look-ahead 的代价**：见[音频驱动口型篇第 7 节](/deep-learning/audio-driven-lipsync/#7-协同发音look-ahead-与延迟-口型权衡)。

## 1. 背景

### 1.1 为什么不是“把 TTS 的声音喂给视频模型”这么简单

假设你已经有了一个能根据音频实时生成嘴型的数字人模型。最朴素的做法是写个脚本：用户说一句话，转文字，问大模型，把答案交给 TTS 合成整段声音，再把整段声音丢给数字人模型生成整段视频，最后一起播放。它能跑，但体验很差，原因有三个：

1. **等得太久。** 每一级都等上一级做完整句才开始，延迟是“各级整句耗时之和”，动辄 5–10 秒。真人对话里，回应超过一秒就会觉得对方“卡了”。
2. **插不了话。** 一整段声音和视频已经生成并排好了队，用户一开口，系统没有任何办法让它们同时停下来。
3. **视频一会儿有一会儿没有。** 每次回复才启动模型，嘴巴从静止突然开始动，画面会跳；用户说话的时候数字人像死机一样僵着。

所以这是一个**系统**问题：每一级都必须流式（拿到一点就开始算），整条链路必须能被一个信号打断，视频流必须始终是热的。Muse 的做法是把这些都做成 token 级流式（[Muse 解析第 9 节](/deep-learning/muse-realtime-avatar/#9-端到端延迟分析)）；本文讨论的是中小规模团队或独立开发者可落地的工程方案。

### 1.2 一个类比：同声传译 + 表演者

把整套系统想成一场有同声传译的现场演出。听众（用户）说话时，**导演**（VAD + 端点检测）判断“他说完了没有”；**编剧**（LLM）一边想一边把台词递出去；**配音演员**（TTS）拿到半句台词就开始念；**演员的脸**（数字人模型）听着配音，一小段一小段地做表情；**转播车**（WebRTC）把画面和声音同步送到观众席。如果观众突然插话，导演必须立刻喊停：配音演员闭嘴、编剧停笔、转播车里已经排好的画面全部作废，演员还要自然地从“说话”切换成“倾听”，脸上不能出现“卡一下再重置”的画面。

这个类比里有两条路线：

- **路线 A（级联）**：导演、编剧、配音分工明确，每个人都可以换（换 LLM、换一个克隆了目标音色的配音）。代价是传话的次数多，每次传话都有延迟。
- **路线 B（语音大模型）**：编剧和配音是同一个人，直接“听了就说”，传话少、能边听边说，但这个人的嗓音和台词风格是他自己的，要换成目标音色、挂自有知识库就难得多。

### 1.3 三个要回答的问题

1. **语音侧怎样选？** 第 3 节对比两条路线，并给出能直接用的开源组件。
2. **状态怎样管？** 待机、倾听、说话、打断四个状态怎样切换，才能让视频不停、嘴型不跳、150–250 ms 内停嘴（第 4、5 节）。
3. **放哪里跑？** 本地 16GB 消费级 GPU、数据中心 / 48–80GB 级服务器 GPU + WebRTC 推流，延迟差多少、显存怎么分（第 6、7 节），并用一个仿真看这些项叠起来的效果（第 8 节）。

最后第 9 节给出单卡实时推理的工程清单，第 10 节把 5 篇文章串成一份 Phase 1–4 的落地路线。读完应该能：画出整条管线并说出每一跳的延迟量级；解释 Barge-in 为什么必须“五个队列一起清并回滚 KV Cache”；回答“放服务器会增加多少延迟、为什么交互体验没有想象的那么糟”；并判断本地 16GB 卡该装什么、不该装什么。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$T_c$$ | 一个数字人块对应的媒体时长，本文取 8 帧 @ 25 fps = 320 ms，也是每块的**截止预算** | `CHUNK_MS` | 标量 |
| $$t_{\text{vad}}$$ | 用户停声到系统判定“说完”的端点延迟 | `t_vad` | 标量 |
| $$t_{\text{llm}},\ t_{\text{tts}}$$ | LLM 首 token 延迟、TTS 首个音频块延迟 | `t_llm`、`t_tts` | 标量 |
| $$t_{\text{dit}},\ t_{\text{vae}}$$ | 一块的 DiT 去噪（$$K$$ 步）与因果 VAE 解码耗时 | `dit`、`vae` | 标量 |
| $$t_{\text{enc}},\ t_{\text{dec}}$$ | 服务器视频硬件编码、客户端解码与渲染 | `enc`、`dec` | 标量 |
| $$\text{RTT}$$ | 往返时延；单程取 $$\text{RTT}/2$$ | `half_rtt` | 标量 |
| $$t_{\text{jb}}$$ | 客户端 jitter buffer（抖动缓冲）深度 | `jbuf` | 标量 |
| $$a_k,\ p_k$$ | 第 $$k$$ 块到达客户端的时刻、计划播放时刻 | `arrive[k]` | `(N,)` |
| TTFF | 首帧延迟：用户停声到第一帧画面开始播放 | `ttff` | 秒 |
| $$e$$ | turn id（epoch）：每次打断加 1，用来作废旧数据 | `epoch` | 整数 |
| $$t_{\text{stop}},\ t_{\text{resume}}$$ | 打断后“嘴和声音停住”的时间、“倾听画面恢复”的时间 | | 标量 |

本文所有时间从“用户停声”或“用户开口”起算，单位毫秒；时间戳记号和[开源架构篇](/deep-learning/realtime-avatar-open-arch/#2-符号约定)里的块、sink、窗口保持一致，不再重复定义。

## 3. 两条语音侧路线与整体管线

### 3.1 路线 A：级联流式

级联路线把对话拆成四个可以各自替换的流式模块（图 1 上半）：

1. **VAD + 语义端点检测。** VAD（voice activity detection，检测有没有人声）用 Silero VAD 这类小模型，每 30 ms 左右一帧、CPU 上不到 1 ms，只回答“现在有声音吗”。但“停声”不等于“说完”：人说话会停顿、思考。所以还要一层**语义端点检测**，Pipecat 的 Smart Turn 就是一个小的音频端点模型，直接看最后一段语音判断“这句话完整了没有”，比单纯“静音 700 ms 就算说完”更快也更少抢话 [[7]](#ref-7)。
2. **流式 ASR。** 在用户说话期间就持续出文字，说完时只需要补最后一小段。可选 Whisper-Streaming（把 Whisper 用 local agreement 做成流式）、Deepgram 这类云端流式 API、阿里的 FunASR（对中文友好）[[8]](#ref-8)。关键指标是“端点之后还要多久出最终文本”，好的流式 ASR 是几十毫秒量级（估算）。
3. **流式 LLM。** 用 vLLM / SGLang 本地部署，或直接调云端 API，只关心首 token 延迟和之后的吐字速度 [[9]](#ref-9)。因为 LLM 在自建编排里，可以接 RAG、知识库、工具调用、人设 prompt，这是路线 A 最大的优势。
4. **流式 TTS，带音色克隆。** 这一步决定“数字人像不像目标说话人”。CosyVoice 2、Fish Speech、Chatterbox、F5-TTS 都支持用几秒到几十秒的参考音频做零样本音色克隆 [[8]](#ref-8)；CosyVoice 2 的论文报告流式首包约 150 ms。TTS 一般比实时快几倍（实时因子 RTF 小于 1），所以后面的块会在播放前早早到达，这是后面“网络抖动被吸收”的基础。
5. **音频分块驱动 Avatar。** TTS 每吐出 320 ms 的音频，就可以交给数字人模型生成一块视频（[音频驱动口型篇](/deep-learning/audio-driven-lipsync/#5-时间轴对齐从波形到-latent-帧)讲了音频到 latent 帧的对齐）。

<figure class="ras">
<svg viewBox="0 0 960 470" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Two speech-side routes feeding the avatar">
 <text x="20" y="24" class="lbl">路线 A：级联流式（可控、可挂 RAG、可做音色克隆）</text>
 <rect x="20" y="40" width="100" height="56" rx="8" class="io"/><text x="70" y="64" text-anchor="middle" class="lbl">麦克风</text><text x="70" y="82" text-anchor="middle" class="xs">Opus 20 ms 帧</text>
 <rect x="150" y="40" width="130" height="56" rx="8" class="blue"/><text x="215" y="62" text-anchor="middle" class="lbl">VAD + 端点</text><text x="215" y="80" text-anchor="middle" class="xs">Silero / Smart Turn</text>
 <rect x="310" y="40" width="120" height="56" rx="8" class="blue"/><text x="370" y="62" text-anchor="middle" class="lbl">流式 ASR</text><text x="370" y="80" text-anchor="middle" class="xs">Whisper-S / FunASR</text>
 <rect x="460" y="40" width="130" height="56" rx="8" class="violet"/><text x="525" y="62" text-anchor="middle" class="lbl">流式 LLM</text><text x="525" y="80" text-anchor="middle" class="xs">RAG · 人设 · 工具</text>
 <rect x="620" y="40" width="150" height="56" rx="8" class="warm"/><text x="695" y="62" text-anchor="middle" class="lbl">流式 TTS + 克隆</text><text x="695" y="80" text-anchor="middle" class="xs">CosyVoice / Fish / F5</text>
 <rect x="800" y="40" width="140" height="56" rx="8" class="green"/><text x="870" y="62" text-anchor="middle" class="lbl">Avatar DiT+VAE</text><text x="870" y="80" text-anchor="middle" class="xs">每 320 ms 一块</text>
 <path d="M120 68 H150 M280 68 H310 M430 68 H460 M590 68 H620 M770 68 H800" class="arr" marker-end="url(#sh)"/>
 <text x="20" y="128" class="sm">串行跳数多：端点 → ASR → LLM 首 token → TTS 首包 → 首块视频。每一跳都是流式，靠“拿到一点就开工”把总和压到约 0.7–1.3 s（估算）</text>

 <text x="20" y="176" class="lbl">路线 B：端到端语音大模型（低延迟、全双工；音色与逻辑受限）</text>
 <rect x="20" y="192" width="100" height="56" rx="8" class="io"/><text x="70" y="216" text-anchor="middle" class="lbl">麦克风</text><text x="70" y="234" text-anchor="middle" class="xs">连续音频流</text>
 <rect x="170" y="186" width="470" height="68" rx="10" class="violet"/>
 <text x="405" y="208" text-anchor="middle" class="lbl">Speech LM：Qwen2.5/3-Omni（Thinker → Talker）· Moshi</text>
 <text x="405" y="228" text-anchor="middle" class="xs">语音进、文本 + 语音 token 出；Moshi 同时建模“用户流 + 自己流”（全双工）</text>
 <text x="405" y="244" text-anchor="middle" class="xs">Qwen3-Omni 报告首包音频约 234 ms；Moshi 理论 160 ms / 实测约 200 ms</text>
 <rect x="670" y="192" width="100" height="56" rx="8" class="warm"/><text x="720" y="216" text-anchor="middle" class="lbl">流式声码</text><text x="720" y="234" text-anchor="middle" class="xs">codec → 波形</text>
 <rect x="800" y="192" width="140" height="56" rx="8" class="green"/><text x="870" y="214" text-anchor="middle" class="lbl">Avatar DiT+VAE</text><text x="870" y="232" text-anchor="middle" class="xs">LiveTalk / AURA 同款</text>
 <path d="M120 220 H170 M640 220 H670 M770 220 H800" class="arr" marker-end="url(#sh)"/>

 <rect x="20" y="300" width="920" height="150" rx="10" class="io dash"/>
 <text x="36" y="324" class="lbl">共用的下游（两条路线完全一样）</text>
 <rect x="36" y="340" width="150" height="60" rx="8" class="green"/><text x="111" y="364" text-anchor="middle" class="lbl">视频块 8 帧</text><text x="111" y="382" text-anchor="middle" class="xs">DiT ∥ VAE 异步流水线</text>
 <rect x="226" y="340" width="150" height="60" rx="8" class="warm"/><text x="301" y="364" text-anchor="middle" class="lbl">编码 / 推流</text><text x="301" y="382" text-anchor="middle" class="xs">本地：直送显示</text>
 <rect x="416" y="340" width="170" height="60" rx="8" class="blue"/><text x="501" y="364" text-anchor="middle" class="lbl">WebRTC（远程时）</text><text x="501" y="382" text-anchor="middle" class="xs">SRTP · RTP 时间戳 · GCC</text>
 <rect x="626" y="340" width="150" height="60" rx="8" class="violet"/><text x="701" y="364" text-anchor="middle" class="lbl">Jitter Buffer</text><text x="701" y="382" text-anchor="middle" class="xs">30–80 ms</text>
 <rect x="816" y="340" width="110" height="60" rx="8" class="io"/><text x="871" y="364" text-anchor="middle" class="lbl">播放</text><text x="871" y="382" text-anchor="middle" class="xs">音画同步</text>
 <path d="M186 370 H226 M376 370 H416 M586 370 H626 M776 370 H816" class="arr" marker-end="url(#sh)"/>
 <text x="36" y="432" class="sm">Barge-in 控制信号（第 5 节）：用户开口 → 同时作废 TTS / DiT / 编码 / 网络 / 播放五处队列</text>
</svg>
<figcaption>图 1　两条语音侧路线。上：级联流式，每一跳都可替换，LLM 能挂知识库、TTS 能克隆目标音色；中：语音大模型直接“语音进、语音出”，延迟低但音色和逻辑被模型绑定；下：数字人 DiT + VAE 之后的链路对两条路线完全一致。图中延迟数字出自论文或为估算（已标注）。</figcaption>
</figure>

### 3.2 路线 B：端到端语音大模型

路线 B 把“听、想、说”放进同一个模型：

- **Qwen2.5 / 3-Omni** 用 Thinker–Talker 结构：Thinker 是理解多模态输入并生成文本的大模型，Talker 以 Thinker 的隐状态为条件、流式地生成语音 token，再由一个轻量的流式声码器还原成波形 [[2]](#ref-2)。Qwen3-Omni 的技术报告给出了冷启动下首包音频延迟约 234 ms 的数字（理论端到端，测试条件以论文为准）。
- **Moshi** 更进一步，做的是**全双工**：模型同时输入“用户的音频流”和输出“自己的音频流”，两路并行预测，不需要显式的“轮次”概念，所以自然能处理打断、插话、“嗯”之类的附和，论文给出理论延迟 160 ms、L4 上实测约 200 ms [[1]](#ref-1)。
- **Unmute** 需要更正一个常见印象：Kyutai 的 Unmute 并不是端到端模型，而是用他们的流式 STT 和流式 TTS 夹着一个任意的文本 LLM，再加语义 VAD，相当于路线 A 的一个高质量开源实现，TTS 支持用一小段音频克隆音色；Moshi 才是路线 B 的代表。
- **和数字人的集成。** LiveTalk 把 Qwen3-Omni 的流式语音输出直接接到 4 步因果视频扩散，说话端是语音大模型，视频端只当“消费者” [[3]](#ref-3)；AURA 则用 Moshi 家族的 Mimi 特征作为驱动，天然适合挂在 Moshi / Unmute 后面 [[4]](#ref-4)。两者在[开源架构篇第 3 节](/deep-learning/realtime-avatar-open-arch/#3-五个开源系统速览)已经对比过。

路线 B 的限制来自“语音大模型是个黑盒”：它自己的声音通常是预置的几个音色，音色克隆需要微调或额外的声码环节；自定义逻辑（RAG、工具调用、严格的话术）只能靠 prompt 或外挂；而且它给出的是语音 token / 波形，仍然需要把音频送进数字人模型。

### 3.3 对比与选型

| 维度 | 路线 A：级联流式 | 路线 B：端到端语音大模型 |
|---|---|---|
| 首个音频字节延迟 | 端点 + ASR 尾部 + LLM 首 token + TTS 首包，约 0.5–1.0 s（估算） | 模型直接出语音，论文报告 0.2–0.3 s 量级（不含数字人） |
| 打断 | 要自己做（第 5 节） | 全双工模型（Moshi）原生支持；非全双工的（Qwen-Omni）仍要自己做轮次控制 |
| 目标音色 | 零样本克隆成熟（CosyVoice / F5 / Chatterbox / Fish） | 受限，需要微调或额外声码环节 |
| 知识库 / RAG / 工具 | 天然支持，LLM 可任意替换 | 靠 prompt 或外挂，受限 |
| 语气自然度 | 取决于 TTS，文本 → 语音会丢失用户语气信息 | 能感知用户语气、能顺着说 |
| 显存 / 部署 | 模块多，可分散到云端和本地 | 一个大模型（Qwen3-Omni 是 30B 级 MoE，Moshi 7B），单卡 16GB 放不下全精度 |
| 最适合 | **定制数字人**：要目标音色、要接入自有知识库 | 通用助手式陪聊、追求极低延迟 |

**本文的选择**：定制数字人的核心诉求是“音色一致、知识可控”，所以主线用路线 A，把 LLM 放云端 API（或本地小模型）、TTS 用支持音色克隆的流式模型；路线 B 作为后续把“自然语气和全双工”补上的升级路径。两条路线下游完全一致，所以这个选择不影响后面所有关于状态机、Barge-in、部署的讨论。

## 4. 状态机：待机、倾听、说话

### 4.1 四个状态与转移

数字人系统在任何时刻都处于下面四个状态之一（图 2）：

- **Idle（待机）**：没人说话，数字人做小动作（眨眼、微微呼吸）。
- **Listening（倾听）**：用户在说话。数字人看着对方、点头；用户说完、LLM 还没出声的那段“思考”可以当作 Listening 的子状态，做出歪头等动作，掩盖几百毫秒的空白。
- **Speaking（说话）**：TTS 的音频块驱动嘴型。
- **Interrupted（打断）**：一个**瞬态**，用户在 Speaking 期间开口，系统进入这里完成清空和回滚，然后落入 Listening。

<figure class="ras">
<svg viewBox="0 0 960 330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Avatar state machine">
 <rect x="30" y="110" width="150" height="76" rx="12" class="io"/><text x="105" y="142" text-anchor="middle" class="lbl">Idle 待机</text><text x="105" y="162" text-anchor="middle" class="xs">静音条件 · 微动作</text>
 <rect x="300" y="110" width="170" height="76" rx="12" class="blue"/><text x="385" y="142" text-anchor="middle" class="lbl">Listening 倾听</text><text x="385" y="162" text-anchor="middle" class="xs">静音条件 · 点头 / 歪头</text>
 <rect x="600" y="110" width="170" height="76" rx="12" class="green"/><text x="685" y="142" text-anchor="middle" class="lbl">Speaking 说话</text><text x="685" y="162" text-anchor="middle" class="xs">TTS 音频块驱动嘴型</text>
 <rect x="440" y="250" width="200" height="60" rx="12" class="red"/><text x="540" y="276" text-anchor="middle" class="lbl">Interrupted（瞬态）</text><text x="540" y="294" text-anchor="middle" class="xs">epoch +1 · 清五个队列 · KV 回滚</text>
 <path d="M180 140 H300" class="arr a" marker-end="url(#sh-a)"/><text x="240" y="132" text-anchor="middle" class="xs">VAD 开口</text>
 <path d="M470 140 H600" class="arr g" marker-end="url(#sh-g)"/><text x="535" y="132" text-anchor="middle" class="xs">端点 + 首块音频</text>
<text x="535" y="214" text-anchor="middle" class="xs" opacity="0"> </text>
 <path d="M685 186 V225 Q685 250 640 270" class="arr r" marker-end="url(#sh-r)"/><text x="725" y="236" class="xs">用户插话</text>
 <path d="M440 275 Q330 270 350 190" class="arr r" marker-end="url(#sh-r)"/><text x="330" y="250" class="xs">回到倾听</text>
 <path d="M685 110 C685 60 105 60 105 110" class="arr dash" marker-end="url(#sh)"/><text x="400" y="58" text-anchor="middle" class="xs">说完且用户未再开口 → Idle</text>
 <text x="105" y="230" text-anchor="middle" class="sm">视频流与 KV Cache</text>
 <text x="105" y="248" text-anchor="middle" class="sm">在四个状态里始终运行</text>
</svg>
<figcaption>图 2　数字人状态机。四个状态共用同一条视频生成流水线，切换的只有“音频条件”（静音或 TTS 音频）和少量上层控制；Interrupted 是瞬态，负责清队列和回滚，然后落到 Listening。</figcaption>
</figure>

### 4.2 为什么视频流不能停

这一点承接 [Muse 解析第 9.3 节](/deep-learning/muse-realtime-avatar/#93-一个容易忽略的点视频流从来不停)：用户说话时 Avatar 也要持续生成待机和倾听的画面，视频流和推流通道一直是热的。轮到它说话时，只是输入的语音从“静音”变成“有内容”。把这件事从“推断”落成工程，有三个理由：

1. **冷启动太贵。** 启动一次生成要暖机 kernel、重新建 KV Cache、重新注入参考图。参考图 token 的编码和 sink 的 KV 在会话开始时就应当算好并常驻显存（[开源架构篇第 5 节](/deep-learning/realtime-avatar-open-arch/#5-参考锚点与身份注入)）；如果每次回复都重来，首帧要多出几百毫秒。
2. **画面不能断。** 用户盯着屏幕，如果在“倾听”时画面卡成一张静止图，会立刻显得不是活的；WebRTC 视频轨一旦停止发包，接收端的拥塞估计和 jitter buffer 状态也会重置，再次启动时容易出现一次花屏或码率爬升的卡顿。
3. **算力是可预测的。** 因果块模型每 $$T_c=320$$ ms 算一块，负载恒定；让它一直算，反而比忽快忽慢好调度（参考 Muse “12 路 × 20 ms ≈ 75% 预算”那笔账，[Muse 解析第 9.5 节](/deep-learning/muse-realtime-avatar/#95-算力账一张卡-12-路是怎么算出来的)）。

代价是即使在 Idle 也要占着 GPU：单路时没什么，多路并发时 Idle 路可以降级（比如降到更少的去噪步或更低的块频率，估算可省一半以上算力），但不要彻底停。

### 4.3 三态无缝切换：静音条件下的 KV Cache 怎样保持连续

关键观察：**Idle、Listening、Speaking 在模型眼里只是“音频条件不同”，不是三个模型，也不是三个缓存。** 对流式块因果 DiT（见[DiT 篇第 3 节](/deep-learning/dit/#3-整体结构和前向过程)），每一块的输入是：

- 当前块的噪声 latent；
- 当前块对应的音频特征（经 cross-attn 注入，见[音频驱动口型篇第 6 节](/deep-learning/audio-driven-lipsync/#6-注入-dit三种写法与多条件-cfg)）；
- 滚动 KV Cache（sink + 最近若干块的历史，[开源架构篇第 6 节](/deep-learning/realtime-avatar-open-arch/#6-滚动-kv-cache-与-rope-时间位置重映射)）。

状态切换只改变第二项。所以：

1. **Idle / Listening 用“静音音频”做条件。** 把静音编码成同一种音频 token 或特征（比如 Mimi 对静音的编码，或 Wav2Vec 对零输入的输出），走同一条 cross-attn 通路。不需要另一个模型，也不需要清空 KV Cache：历史块里的画面（已经是“数字人这几秒的样子”）继续作为上下文，这就是“KV Cache 连续”的含义。
2. **训练里必须见过静音段和切换。** 如果训练数据全是“持续说话”，模型对静音条件的行为未定义，会出现嘴一直小幅抖动、表情僵住或身份漂移。训练集要包含真人的倾听片段（说话人沉默、点头、眨眼），并随机拼接“说话 → 静音 → 说话”，Self-Forcing 式的 rollout 也要包含这些切换（[快速视频扩散篇第 7 节](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样)）。这是个人微调时最容易漏的数据设计。
3. **音频边界要平滑。** TTS 停止时不要在波形中间硬切到零：先做几十毫秒的淡出，再接静音。硬切在频谱上是一个宽带冲击，音频编码器会给出一个异常特征，模型可能误解为一个爆破音而张一下嘴。
4. **位置轴要接续。** 静音块和说话块都按时间顺序继续往 KV Cache 里追加，位置索引（RoPE，见 [Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）照常滚动，不重置时间轴（滚动与重映射见[开源架构篇第 6 节](/deep-learning/realtime-avatar-open-arch/#6-滚动-kv-cache-与-rope-时间位置重映射)）；重置位置轴会让 sink 与当前块的相对距离突变，是画面“跳一下”的常见原因。

用一句话概括：状态切换发生在**条件层**，缓存和位置轴保持连续；只有打断（第 5 节）需要碰缓存，而且只回滚到“最后一块真正播放过的画面”，不重置。

## 5. Barge-in：150–250 ms 内停嘴并切回倾听

### 5.1 为什么难：五个队列在不同机器上各自排着队

用户在数字人说话时开口，系统要做的事看上去只有“停”，但此刻有**五处**都还装着旧内容：

| 队列 | 位置 | 里面是什么 | 怎么清 |
|---|---|---|---|
| ① 客户端播放缓冲 | 浏览器 / 播放器 | 已收到、还没播的音频与视频帧 | 本地静音并丢弃，不等服务器 |
| ② WebRTC / 网络在途 | 链路上与 jitter buffer | 已编码发出的包（约 $$\text{RTT}/2$$ + $$t_{\text{jb}}$$） | 无法召回，靠 turn id 在客户端丢弃 |
| ③ 编码队列 | 服务器 | NVENC 里排队的帧 | 丢弃未发送帧；不要重配编码器，避免强制关键帧 |
| ④ DiT / VAE 正在算的块 | GPU | 一个 in-flight 块（可能已算了几步） | 在步边界中止；这块的 KV 不提交 |
| ⑤ TTS / LLM 流 | 服务 | 已生成未消费的音频块、还在吐的 token | 取消异步任务，并记录“实际说到哪” |

这五处分属不同进程甚至不同机器，如果依次清，每一处都要等上一级通知，总延迟是各级之和；而且清得不同步会出现两种典型事故：

- **回放旧音频**：播放器里还剩 200 ms 的旧 TTS，用户已经开口了，数字人还在“念完”；或者 TTS 取消了，但 jitter buffer 里的音频又播出来一小段。
- **闪屏 / 跳帧**：服务器把还没播的块的 KV 已经提交，打断后继续生成时，接的是“客户端从没看过的画面”，视觉上跳一下；或者为了“干净”把编码器重配置，产生一个大关键帧，带来一次卡顿。

### 5.2 解法：turn id + 客户端先停 + 服务器回滚

三条原则，对应图 2 的 Interrupted 状态：

1. **用 turn id（epoch）作废旧数据，而不是等队列排空。** 每次打断 $$e \leftarrow e+1$$；所有 TTS 块、视频块、数据包都带它产生时的 $$e$$。任何环节收到 $$e_{\text{item}} < e$$ 的东西直接丢。这样“清空五个队列”变成一次**广播一个整数**，队列可以异步地、慢慢地被丢掉，不会播出旧内容。
2. **客户端先停，不等服务器。** 浏览器里就有 VAD 和 AEC（见 5.4）：检测到开口，**本地**立刻把输出音量降到 0（一个音频量程内就生效，几毫秒）、停止嘴型对应的音频，同时通过 WebRTC DataChannel 通知服务器 $$e \leftarrow e+1$$ 和“最后播放到第几块”。所以“嘴和声音停住”的时间 $$t_{\text{stop}}$$ 只依赖本地检测，**与网络 RTT 无关**；只有“倾听画面恢复”的 $$t_{\text{resume}}$$ 要付一个往返。
3. **KV Cache 回滚到最后一块播放过的画面。** 服务器通常比播放进度超前 1–3 块（生成快于实时）。这些块的 K、V 已经提交，但用户没看到。收到“最后播放到第 $$j$$ 块”后，把滚动 KV Cache 的有效长度截断到第 $$j$$ 块，丢弃之后的块，并把 in-flight 的块丢掉（DiT 在步边界中止，一步约几十毫秒，这是中止粒度）。然后用静音条件继续生成“倾听”块，它接在用户真正看到的最后一帧后面，不跳帧；滚动 KV 是按块的环形缓冲，截断只是改指针，几乎不花时间。

编码器不重配置，只换帧源：帧仍然连续地送进同一个 NVENC 会话，编码器不会因为内容突变而强制关键帧（场景突变时编码器本来也会自适应插 I 帧，但不手动重配就不会出现额外的整帧重建延迟）。

### 5.3 两级打断：别被“嗯”和咳嗽打断

150–250 ms 的目标和“别误触发”是矛盾的：用户说的“嗯”“对”“哦”这类附和，或者咳嗽、环境噪声，不应该让数字人闭嘴。实用的折中是**两级**：

- **一级（软）**：VAD 连续约 80–100 ms 检测到人声，立刻把数字人的声音**降音量（ducking）**并减小嘴型幅度，但不清队列。这一步可逆，如果后面发现是误触发，在几百毫秒内渐变恢复。
- **二级（硬）**：人声持续超过约 300 ms，或流式 ASR 出现了实词（而不是语气词），确认是真打断，才执行 5.2 的完整清理。

这样用户的感知是“我一开口它就收声”（一级），而误触发只带来一次轻微的音量起伏，而不是被打断后要重新生成。

### 5.4 AEC 为什么是必须的

数字人的声音从扬声器播出，会被同一台设备的麦克风收进去。如果没有回声消除（acoustic echo cancellation，AEC），VAD 会把“数字人自己的声音”当成用户开口，系统会不停地**自我打断**：说一个字就被自己打断。AEC 的做法是用“即将播放的参考信号”去估计并减去麦克风里的回声。浏览器的 `getUserMedia({echoCancellation: true})` 内置 WebRTC 的 AEC3，参考信号由浏览器的播放路径自动提供，这是 Web 端最省事的方案。本地桌面应用要么走 WebRTC 的音频处理模块，要么用系统的回声消除（耳机能物理上规避大部分问题，但数字人常用外放）。工程上记两点：

- AEC 需要播放延迟稳定；jitter buffer 反复伸缩会让回声路径漂移，残余回声增大，所以播放链路尽量**固定深度**，不要做激进的自适应伸缩；
- 即使有 AEC 也会有残余回声，所以 VAD 阈值要比普通场景更保守，这正是上面“两级打断”要有二级确认的另一个原因。

### 5.5 最小版本：一个 turn id 控制器

下面是把 5.2 的三条原则写成最小代码（只做控制逻辑，不含真实的 GPU / 网络）。`kv` 列表代表已提交块，`play_q` 是已生成待播放的块：

```python
from collections import deque

class AvatarController:
    def __init__(self):
        self.epoch = 0                   # turn id e
        self.state = "IDLE"
        self.tts_q, self.dit_q = deque(), deque()
        self.play_q = deque()            # (epoch, chunk_id) already generated, not yet played
        self.kv = []                     # committed chunk ids (rolling KV cache, chunk granularity)
        self.last_played = -1            # reported by the client

    def on_user_voice(self):
        if self.state == "SPEAKING":
            self.barge_in()
        elif self.state == "IDLE":
            self.state = "LISTENING"

    def barge_in(self):
        self.epoch += 1                  # invalidates everything produced before
        self.tts_q.clear(); self.dit_q.clear(); self.play_q.clear()
        del self.kv[self.last_played + 1:]   # roll KV back to the last chunk the user actually saw
        self.state = "LISTENING"

    def commit(self, epoch, chunk_id):   # called when DiT finishes a chunk
        if epoch != self.epoch:          # stale in-flight chunk: drop, do not touch KV
            return False
        self.kv.append(chunk_id)
        self.play_q.append((epoch, chunk_id))
        return True

    def play_next(self):                 # called by the player at each 320 ms slot
        while self.play_q:
            e, c = self.play_q.popleft()
            if e == self.epoch:
                self.last_played = c
                return c
        return None
```

### 5.6 代码检查

```python
ctl = AvatarController()
ctl.state = "SPEAKING"
for c in range(4):                       # server is 4 chunks ahead of playback
    assert ctl.commit(0, c)
assert ctl.play_next() == 0 and ctl.play_next() == 1
ctl.on_user_voice()                      # barge-in while chunks 2, 3 are committed but unplayed
assert ctl.state == "LISTENING" and ctl.epoch == 1
assert ctl.kv == [0, 1]                  # KV rolled back to what the user saw
assert ctl.play_next() is None           # no old audio / video replays
assert ctl.commit(0, 4) is False         # a chunk that was in flight on the GPU is discarded
assert ctl.commit(1, 2) and ctl.kv == [0, 1, 2]   # listening chunk continues from chunk 1
```

这段检查把 5.1 的两类事故都覆盖了：`play_next` 返回 `None` 对应“不回放旧内容”，`kv == [0, 1]` 与后续追加块 2 对应“接在用户最后看到的画面后面”。

### 5.7 时间账：为什么能压进 150–250 ms

把 $$t_{\text{stop}}$$ 拆开（本地检测、与 RTT 无关）：

<span id="eq-1"></span>

$$
t_{\text{stop}} = t_{\text{det}} + t_{\text{flush}}\approx 80 + 10 \approx 90\ \text{ms}
\tag{1}
$$

$$t_{\text{det}}$$ 是带 AEC 的 VAD 起声检测（一级软打断的 80–100 ms 就是这一项），$$t_{\text{flush}}$$ 是本地丢弃播放缓冲并静音。而 $$t_{\text{resume}}$$（倾听画面开始出现）要走一个往返：

<span id="eq-2"></span>

$$
t_{\text{resume}} = t_{\text{det}} + \tfrac{\text{RTT}}{2} + t_{\text{abort}} + t_{\text{render}}^{\text{short}} + t_{\text{enc}} + \tfrac{\text{RTT}}{2} + t_{\text{jb}} + t_{\text{dec}}
\tag{2}
$$

其中 $$t_{\text{abort}}\le$$ 一个去噪步（约几十毫秒），$$t_{\text{render}}^{\text{short}}$$ 是渲染一个“倾听”块的时间。本地部署 $$\text{RTT}=0$$、没有编码，$$t_{\text{resume}}$$ 约 250–300 ms；远程部署再加一个 RTT 加编码解码。对用户来说，“嘴停住”（式 (1)，约 100 ms）是体感“被听到”的信号，画面恢复倾听晚一点可以靠客户端**保持最后一帧或做轻微的本地淡化**掩盖。第 8 节的仿真会给出三种部署下两项的数字。

## 6. 为什么必须是 WebRTC

远程部署时，视频和音频要从服务器送到用户的浏览器或客户端。常见的传输选项里，只有 WebRTC 同时满足交互数字人的三个要求：低延迟、音画同步、对丢包和拥塞的实时适应。

| 传输 | 底层 | 典型端到端延迟 | 为什么不行 / 行 |
|---|---|---|---|
| **WebRTC** | UDP + SRTP + RTP | 几百毫秒量级 | 为实时通话设计 |
| WebSocket 传 MJPEG / 帧 | TCP | 网络好时可低，丢包时抖动大 | TCP 的队头阻塞：一个包丢了，后面的数据全等重传（至少多一个 RTT），画面和声音一起卡 |
| HLS / LL-HLS | HTTP 分片 | 秒级（分片几秒；LL-HLS 也在 2 s 左右） | 为点播和直播设计，分片本身就是延迟 |
| RTMP | TCP | 通常 1–3 秒（估算） | 推流协议，为主播到 CDN 设计；播放端要缓冲 |

WebRTC 的关键点：

1. **UDP + SRTP：丢了就丢了。** 视频帧丢个别包，可以用 NACK 重传（RTT 小的时候来得及）、FEC，或者接收端直接跳过、请求一个关键帧（PLI）；不会像 TCP 那样把后面的所有帧都堵住。对实时场景，“晚到的帧等于没到”，丢掉比等待更好。
2. **RTP 时间戳 + RTCP Sender Report：音画同步。** 音频和视频是两条独立的 RTP 流，各自按自己的采样时钟打时间戳。发送端定期发 RTCP SR，把“RTP 时间戳”和“NTP 墙钟”对应起来；接收端据此把两路映射到同一条墙钟时间线，再让两个 jitter buffer 对齐，音画偏差保持在几十毫秒以内 [[5]](#ref-5)。数字人的“口型对不上声音”问题很大一部分就是靠这个解决的，前提是音频和视频在服务器这边就带着一致的时间戳。
3. **拥塞控制。** WebRTC 内置基于延迟梯度和丢包的拥塞控制（GCC），根据网络状况调整视频码率。工程上要配合降级策略：带宽下降时优先**降码率 / 降分辨率 / 降帧率**，其次再丢帧；音频优先级高于视频（用户听不清比画面糊更难受）。
4. **DataChannel 传控制消息。** 打断信号、turn id、“最后播放块”回报走同一条 WebRTC 连接的 DataChannel（SCTP over DTLS），不需要另开 WebSocket，也共享同一条 NAT 穿透后的路径。
5. **音频编码：Opus。** 默认 20 ms 一帧，在同一帧里完成压缩和打包，这就是后面延迟账里“Opus 20 ms”一项的来源 [[6]](#ref-6)。

局限也要说清楚：WebRTC 接收端的 jitter buffer 是浏览器内部实现，你不能精确控制“丢弃缓冲里的 N ms 音频”，所以前面 5.2 强调客户端本地静音和 turn id，而不是指望“清空 WebRTC 缓冲”。

## 7. 部署拓扑与延迟账：本地 16GB 消费级 GPU vs 数据中心 / 48–80GB 级服务器 GPU

回到最实际的问题：**放服务器上，是不是会增加音视频流传输延迟？** 短答案是：**会，但只增加在“链路上多出来的几跳”，大约 80–200 ms；而且它是交互延迟，不影响流畅度**。下面先给出三种拓扑，再逐项算账。

### 7.1 三种拓扑

<figure class="ras">
<svg viewBox="0 0 960 400" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Three deployment topologies">
 <text x="20" y="24" class="lbl">方案 1：全本地（16GB 消费级 GPU 独占 Avatar；对话走云端 API）</text>
 <rect x="20" y="36" width="560" height="70" rx="10" class="green dash"/>
 <rect x="34" y="48" width="86" height="46" rx="6" class="io"/><text x="77" y="76" text-anchor="middle" class="sm">麦克风 · AEC</text>
 <rect x="134" y="48" width="86" height="46" rx="6" class="blue"/><text x="177" y="76" text-anchor="middle" class="sm">VAD · 状态机</text>
 <rect x="236" y="48" width="140" height="46" rx="6" class="green"/><text x="306" y="68" text-anchor="middle" class="sm">本地 GPU：DiT ∥ VAE</text><text x="306" y="84" text-anchor="middle" class="xs">FP8 / NVFP4 · 常驻</text>
 <rect x="392" y="48" width="86" height="46" rx="6" class="io"/><text x="435" y="76" text-anchor="middle" class="sm">显示 · 扬声器</text>
 <path d="M120 71 H134 M220 71 H236 M376 71 H392" class="arr" marker-end="url(#sh)"/>
 <rect x="640" y="40" width="300" height="62" rx="10" class="violet"/><text x="790" y="64" text-anchor="middle" class="lbl">云端：ASR / LLM / TTS API（文本 / 音频）</text><text x="790" y="84" text-anchor="middle" class="xs">只传文字与 Opus 音频，几十 kbps</text>
 <path d="M580 71 H640" class="arr dash v" marker-end="url(#sh-v)"/>

 <text x="20" y="144" class="lbl">方案 2：混合（云端大模型 + 本地 GPU 渲染）——传的只有音频</text>
 <rect x="20" y="156" width="270" height="70" rx="10" class="green dash"/><text x="155" y="176" text-anchor="middle" class="lbl">本地：GPU 渲染 + 播放</text><text x="155" y="196" text-anchor="middle" class="xs">收到 TTS 音频块 → 立刻开算 → 本地显示</text><text x="155" y="212" text-anchor="middle" class="xs">无视频编码、无视频网络</text>
 <rect x="410" y="156" width="530" height="70" rx="10" class="violet dash"/><text x="675" y="176" text-anchor="middle" class="lbl">云服务器（数据中心 / 48–80GB GPU）：ASR · LLM（vLLM）· 克隆 TTS</text><text x="675" y="196" text-anchor="middle" class="xs">TTS 比实时快 → 音频块提前到达，网络抖动被缓冲吸收</text><text x="675" y="212" text-anchor="middle" class="xs">RTT/2 只加在“音频到达”上</text>
 <path d="M290 182 H410" class="arr a" marker-end="url(#sh-a)"/><path d="M410 205 H290" class="arr v" marker-end="url(#sh-v)"/>

 <text x="20" y="266" class="lbl">方案 3：全服务器 + WebRTC 推流（客户端只是浏览器）</text>
 <rect x="20" y="278" width="150" height="100" rx="10" class="io dash"/><text x="95" y="300" text-anchor="middle" class="lbl">客户端浏览器</text><text x="95" y="320" text-anchor="middle" class="xs">AEC · VAD · 播放</text><text x="95" y="336" text-anchor="middle" class="xs">jitter buffer 30–80 ms</text><text x="95" y="352" text-anchor="middle" class="xs">解码渲染 10–20 ms</text>
 <rect x="330" y="278" width="610" height="100" rx="10" class="warm dash"/>
 <rect x="344" y="296" width="110" height="62" rx="6" class="blue"/><text x="399" y="324" text-anchor="middle" class="sm">ASR · LLM · TTS</text>
 <rect x="470" y="296" width="130" height="62" rx="6" class="green"/><text x="535" y="318" text-anchor="middle" class="sm">Avatar DiT ∥ VAE</text><text x="535" y="334" text-anchor="middle" class="xs">服务器 GPU</text>
 <rect x="616" y="296" width="120" height="62" rx="6" class="warm"/><text x="676" y="318" text-anchor="middle" class="sm">NVENC 编码</text><text x="676" y="334" text-anchor="middle" class="xs">10–25 ms</text>
 <rect x="752" y="296" width="170" height="62" rx="6" class="violet"/><text x="837" y="318" text-anchor="middle" class="sm">WebRTC 发送</text><text x="837" y="334" text-anchor="middle" class="xs">SRTP · GCC · DataChannel</text>
 <path d="M454 327 H470 M600 327 H616 M736 327 H752" class="arr" marker-end="url(#sh)"/>
 <path d="M170 312 H330" class="arr a" marker-end="url(#sh-a)"/><text x="250" y="304" text-anchor="middle" class="xs">上行 Opus 20 ms + RTT/2</text>
 <path d="M330 350 H170" class="arr w" marker-end="url(#sh-w)"/><text x="250" y="368" text-anchor="middle" class="xs">下行 RTT/2 + 视频</text>
</svg>
<figcaption>图 3　三种部署。方案 1 视频完全不出本机；方案 2 把“重的对话计算”放云端，网络上只跑音频；方案 3 视频也在云端，需要硬件编码和 WebRTC 推流，多出来的跳数就是下面延迟账里的“额外延迟”。</figcaption>
</figure>

### 7.2 远程推流额外增加了多少延迟：逐项手算

只看**方案 3 相比“渲染在本机”多出来的项**（对话侧 VAD / LLM / TTS 不论放哪都要付，只是“放哪”影响是否多一个网络往返）。用户说话到数字人开口，多出的链路是：

<span id="eq-3"></span>

$$
\Delta_{\text{remote}} = \underbrace{t_{\text{opus}}}_{\text{上行打包}} + \underbrace{\tfrac{\text{RTT}}{2}}_{\text{上行}} + \underbrace{t_{\text{enc}}}_{\text{NVENC}} + \underbrace{\tfrac{\text{RTT}}{2}}_{\text{下行}} + \underbrace{t_{\text{jb}}}_{\text{抖动缓冲}} + \underbrace{t_{\text{dec}}}_{\text{解码渲染}}
\tag{3}
$$

| 项 | 量级 | 说明 |
|---|---|---|
| Opus 打包 $$t_{\text{opus}}$$ | 20 ms | WebRTC 默认 20 ms 帧 [[6]](#ref-6) |
| 上行 $$\text{RTT}/2$$ | 10 ms（同城）/ 40 ms（跨区） | 例：同城 RTT 20 ms，跨区 RTT 80 ms |
| NVENC 编码 $$t_{\text{enc}}$$ | 10–25 ms | 低延迟预设、关闭 B 帧；估算，取决于分辨率和预设 |
| 下行 $$\text{RTT}/2$$ | 10 ms / 40 ms | 同上 |
| Jitter buffer $$t_{\text{jb}}$$ | 30–80 ms | 抖动越大越深；估算 |
| 解码 + 渲染 $$t_{\text{dec}}$$ | 10–20 ms | 浏览器硬解 |
| **合计** | 同城约 90–165 ms；跨区约 150–225 ms | 用式 (3) 直接相加：RTT = 20 ms 时下限 20 + 20 + 10 + 30 + 10 = 90，上限 20 + 20 + 25 + 80 + 20 = 165；RTT = 80 ms 时 150–225 |

所以“多 80–200 ms”这个量级是对的，**同城 RTT 小、抖动小时在 100 ms 附近；跨区或无线网络抖动大时可以到 200 ms 以上，而且最坏情况由 jitter buffer 的深度和网络尖峰决定**。

这笔账要放在整条链路里看：

1. **相对总量是小头。** Muse 的 870 ms 里网络加编码占 50–150 ms（[Muse 解析第 9.2 节](/deep-learning/muse-realtime-avatar/#92-870-ms-花在哪视频几乎不占时间)），整条链路 0.7–1.3 s（估算）的话，远程多出 100–200 ms 是 10–20% 的量级；而用户对“回应”的感受阈值大致在半秒到一秒。
2. **它是“交互延迟”，不是“卡顿”。** 流畅度由第 8 节的“块是否按期到达”决定。生成快于实时时，块会提前到达，jitter buffer 吸收抖动，所以远程多出的是**一次性的整体后移**，不是每帧都卡。
3. **服务器卡更快，会抵消一部分。** 数据中心 / 48–80GB 级服务器 GPU 的算力比 16GB 消费级 GPU 更高、显存更大，一块的 DiT + VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）时间更短，首块渲染可能节省近百毫秒，抵消一部分网络项；第 8 节仿真里“同城服务器”的 TTFF 与本地几乎持平正是这个原因。**但这个抵消取决于卡的实际性能，作者没有两类 GPU 在同一模型上的实测数字，所以本文的仿真把两者的耗时作为假设输入。**
4. **打断更敏感。** 5.2 的“客户端先停”让 $$t_{\text{stop}}$$ 不依赖 RTT；方案 3 里只有倾听画面的恢复多一个 RTT。如果没有客户端本地检测，每次打断要等音频上行 + 服务器检测 + 下行，$$t_{\text{stop}}$$ 会直接多一个 RTT 加缓冲，这时远程部署对“能不能被打断”的体感影响比对首帧的影响更明显。

方案 2（混合）的账不一样：渲染在本地，网络上只传音频。TTS 在云端以快于实时的速度生成，后面的音频块在播放之前就到了，网络抖动只会让某一块晚到几十毫秒，被“提前量”吸收；多出来的延迟主要是首块音频的 $$\text{RTT}/2$$，大约十几到几十毫秒，没有视频编码、网络、jitter buffer 和客户端解码，**这是延迟最优的“云端大模型 + 本地渲染”组合**，代价是用户必须有一块能实时渲染的本地 GPU。

### 7.3 16GB 显存账：16GB 消费级 GPU 怎样装下一个数字人

方案 1 和 2 的难点在显存：本地单卡只有 16GB 显存，操作系统桌面与显示合成器还要占去 1–1.5 GB（估算）。下面按“Wan 2.1 1.3B 系 Avatar”估算（权重、KV Cache 的公式见[开源架构篇第 4 节](/deep-learning/realtime-avatar-open-arch/#4-13b-与-14b真实的架构差异与硬件门槛)）：

| 项目 | FP8 / 4-bit 量化后的显存（估算） | 说明 |
|---|---|---|
| Avatar DiT 权重（1.39B） | 约 1.4 GiB（FP8）/ 0.7 GiB（FP4） | 开源架构篇第 4 节手算的 1.39B 参数 |
| 滚动 KV Cache | 约 1 GiB | 512×512、每 latent 帧 1024 token，sink 加 4 帧窗口约 5 个 latent 帧，按每 token 180 KiB（BF16）算，约 0.9 GiB；KV 也量化可减半 |
| 因果 VAE + 激活 + 中间张量 | 约 2–3 GiB | 估算，随分辨率和实现变化 |
| 音频特征模块（Mimi / Wav2Vec 类） | 0.3–0.6 GiB | |
| **Avatar 合计** | **约 5–6 GiB** | 比开源架构篇的 6–10 GiB 区间下限略低，是 FP8 + 小窗口的假设 |
| 桌面 / 系统保留 | 1–1.5 GiB | |
| **剩给其他模型** | **约 8–9 GiB** | |

剩下 8–9 GiB 理论上还能放一些东西：

| 模块 | 显存（估算） | 是否建议放本地单卡 |
|---|---|---|
| ASR：Whisper small / 中文 FunASR 小模型 | 0.5–1 GiB | 可放，也可放 CPU |
| LLM：4B 级 4-bit | 约 2.5–3 GiB（含 KV） | **勉强**：显存够，但会和 DiT 抢算力 |
| LLM：8B 级 4-bit | 约 5–6 GiB | 不建议：占掉大部分余量 |
| TTS：0.5B 流式克隆 | 约 1–2 GiB | 可放，但同样抢算力 |

**显存够不代表实时够**：DiT 去噪是计算密集的，要在 320 ms 的预算里连续跑；LLM 解码是带宽密集的；TTS 是小而碎的 kernel。三者共享一块 GPU 时会互相排队，每块 320 ms 的截止期被挤占，卡顿率上升（这正是第 8 节仿真里“共享”项想表达的）。所以合理的拆分是：

- **首选：本地单卡独占 Avatar**，ASR / LLM / TTS 走云端 API 或自建服务器（方案 2）。显存和算力都留足，渲染的确定性最好；
- **次选：本地小模型**。Avatar 之外只放 ASR + 4B 级 LLM + 0.5B TTS，通过 CUDA 流优先级给 Avatar 最高优先级，并且 LLM / TTS 的突发负载要限速；
- **不建议：** 本地单卡同时装 8B+ LLM、TTS 和 1.3B Avatar，同时还想要稳定的 25 fps。

方案 3（48–80GB 级服务器 GPU 起）在显存上没有压力，一块卡可以同时放 LLM、TTS 和多路 Avatar，只是要付 7.2 节的推流延迟和服务器成本。

## 8. CPU 仿真：首帧、卡顿与打断

脚本 [`pipeline_latency_sim.py`](https://github.com/chaowang15/deep-learning/blob/main/code/avatar/pipeline_latency_sim.py) 用一个离散事件循环（`heapq`）模拟整条链路：用户停声 → 端点 → LLM 首 token → TTS 首块（之后每块早于实时到达）→ DiT（单 stream 的队列）→ VAE（串行共用 stream，或异步独立 stream）→ 编码 + 网络 + jitter buffer + 解码 → 按 $$T_c=320$$ ms 的槽位播放。每个场景跑 3000 次、每次 8 块，CPU 上约 1 秒。

**所有阶段耗时都是假设，不是任何 GPU 的实测**：

- 对话侧（三种部署共用）：端点 220 ms、LLM 首 token 260 ms、TTS 首块 140 ms，TTS 实时因子 0.3；
- 渲染侧：本地单卡一块 DiT 225 ms + VAE 90 ms（刻意设成“串行刚好卡在 320 ms 预算边上”的场景）；服务器 DiT 130 ms + VAE 50 ms，并与其他会话共享（平均额外排队约半个 DiT 时间）；
- 网络：同城 RTT 20 ms、抖动均值 3 ms、1% 概率 +40 ms 尖峰、jitter buffer 40 ms；跨区 RTT 80 ms、抖动均值 12 ms、8% 概率最多 +400 ms 尖峰、jitter buffer 50 ms；NVENC 15 ms。

<figure class="ras">
<img src="/deep-learning/assets/realtime-avatar-system/e2e_latency_sim.png" alt="End-to-end latency simulation"/>
<figcaption>图 4　仿真结果。(a) 首帧延迟（TTFF）的累积分布（异步流水线）；(b) TTFF 的平均构成；(c) 每次对话 P95 的截止期错过率（串行 DiT+VAE 与异步 DiT ∥ VAE）；(d) 打断响应：朴素实现与“客户端先停 + turn id + KV 回滚”的对比。所有阶段耗时都是假设值（见脚本）。</figcaption>
</figure>

### 8.1 结果

脚本输出的数字（随机种子固定，可复现）：

| 部署 | 模式 | TTFF p50 / p95 (ms) | 块错过率（平均） | P95 对话的错过率 |
|---|---|---|---|---|
| 本地 16GB GPU | 串行 DiT + VAE | 945 / 1176 | 21.5% | 85.7% |
| 本地 16GB GPU | 异步 DiT ∥ VAE | 941 / 1178 | 0.0% | 0.0% |
| 同城服务器（RTT 20） | 串行 | 927 / 1186 | 2.5% | 14.3% |
| 同城服务器（RTT 20） | 异步 | 930 / 1191 | 0.9% | 0.0% |
| 跨区服务器（RTT 80 + 抖动） | 串行 | 996 / 1318 | 5.1% | 28.6% |
| 跨区服务器（RTT 80 + 抖动） | 异步 | 998 / 1324 | 2.4% | 14.3% |

“P95 对话的错过率”是 3000 次对话里按每次错过比例排序后的第 95 百分位；每次只有 7 个可错过的块，所以它是 1/7 的整数倍（0%、14.3%、…、85.7%），不要过度解读小数。

打断响应（平均值，毫秒，从用户开口算起）：

| 部署 | 朴素：嘴停 | 朴素：倾听画面 | 工程化：嘴停 | 工程化：倾听画面 |
|---|---|---|---|---|
| 本地 16GB GPU | 418 | 733 | 90 | 279 |
| 同城服务器 | 461 | 641 | 90 | 277 |
| 跨区服务器 | 506 | 686 | 90 | 350 |

### 8.2 怎么读这些数字

1. **首帧延迟：三种部署差别不大。** 同城服务器的 TTFF 与本地几乎持平，跨区约多 60 ms 的 p50 和 150 ms 的 p95 尾部。原因是仿真里服务器卡渲染更快（一块省约 135 ms）、但要多付编码、网络、jitter buffer 和共享排队；这两部分大致相抵。如果把服务器的渲染速度设成和本地一样，同城会多出约 60–80 ms，跨区多出约 110–130 ms，和 7.2 节的手算一致。**这是假设驱动的结论，真正的结论是“账怎么算”，不是这几个数。**
2. **串行 vs 异步：差别在卡顿率，不在首帧。** 首帧是整条链路串联，异步帮不上忙（TTFF 几乎相同）；但稳态下串行要求 $$t_{\text{dit}}+t_{\text{vae}}\le T_c$$，异步只要求 $$\max(t_{\text{dit}},t_{\text{vae}})\le T_c$$：

   <span id="eq-4"></span>

   $$
   \text{串行：}\ t_{\text{dit}}+t_{\text{vae}} \le T_c,\qquad \text{异步：}\ \max(t_{\text{dit}},\,t_{\text{vae}}) \le T_c
   \tag{4}
   $$

   本地场景手算：串行 $$225+90=315$$ ms，只比 320 ms 预算多出 5 ms（1.6%）余量，任何 10% 的算力抖动都会让一块来不及，仿真里 21.5% 的块错过；异步只看较慢的一级 225 ms，余量 95 ms（约 30%），错过率是 0。这和[开源架构篇第 8.3 节](/deep-learning/realtime-avatar-open-arch/#83-dit-与-vae-的异步流水线)里用 AURA 的 DiT 与 VAE 吞吐手算出的“约 39% 潜在提升”是同一件事：**在预算边缘，异步流水线决定能不能实时**。
3. **远程的卡顿来自“抖动尖峰超过缓冲”。** 跨区场景异步仍有 2.4% 的块错过，是 8% 概率的大尖峰超过了 jitter buffer 加上生成提前量。对策：加深 jitter buffer（以首帧延迟换流畅）、降码率、让生成多提前几块、或在客户端遇到缺块时重复最后一帧而不是黑屏。
4. **打断：关键是“客户端先停”。** 朴素实现（等已排队的块播完、再等服务器处理）嘴停要 420–510 ms，倾听画面要 640–730 ms；工程化实现把嘴停压到约 90 ms（式 (1)，与部署无关），倾听画面 280–350 ms（式 (2)，远程多一个 RTT 与编码解码）。要把“倾听画面”也压进 250 ms，需要本地部署或同城，并且 $$t_{\text{render}}^{\text{short}}$$ 比一整块更短（比如用更小的块或保留一份预生成的倾听短片段）。

这个仿真只演示结构：什么项相加、什么项重叠、什么条件下会错过截止期。它**没有**建模 GPU 的真实调度、TCP / UDP 细节、编码器 GOP 结构或浏览器内部的 jitter buffer。要得到自己场景的数字，把脚本里的阶段耗时换成实测值即可。

## 9. 单卡实时推理工程清单

前面第 7 节假设“一块 DiT + VAE 只要 225 ms 或更少”。要让本地 16GB 卡真的达到这个量级，需要把下面这份清单逐项打勾。KV Cache 与量化的原理见[高效推理第 3、6 节](/deep-learning/efficient-inference/#3-kv-cache)，CUDA Graph 与 4-bit QAT 见[快速视频扩散篇第 8 节](/deep-learning/fast-video-diffusion/#8-推理加速4-bit-量化cuda-graph-与融合-kernel)，这里只讲落地。

| # | 项目 | 做什么 | 预期收益（估算 / 来源） |
|---|---|---|---|
| 1 | **`torch.compile`** | 对 DiT block 编译，融合 adaLN、残差、激活等小算子；固定输入形状（块大小、窗口大小固定）避免重编译 | 小模型、小 batch 下常见 1.3–2× 的 kernel 融合收益（估算，需实测）；FlashHead 的加速清单里就有 `torch.compile`（[开源架构篇第 8.3 节](/deep-learning/realtime-avatar-open-arch/#83-dit-与-vae-的异步流水线)） |
| 2 | **CUDA Graph** | 把“一个去噪步”的整个 kernel 序列录成 graph，一次 launch。单路、小 batch 时 GPU 经常在等 Python 和 launch，不是算力不够；`torch.compile(mode="reduce-overhead")` 会自动用 CUDA Graph | 消除小 batch 的 Python / launch 开销，对 20 ms 量级的块特别重要 |
| 3 | **FP8 / NVFP4 量化** | Blackwell 架构（如 RTX 50 系列）的第五代 Tensor Core 原生支持 FP8 和 FP4（含 NVFP4）；权重量化减小显存占用并提高带宽效率，需要在蒸馏阶段做量化感知（见快速视频扩散篇 8.1） | 权重显存减半或减到四分之一；是否真的提速取决于 kernel 与精度损失，需实测画质（口型、牙齿、手部纹理最先坏） |
| 4 | **DiT 与 VAE 双 CUDA Stream** | DiT 在高优先级 stream 上去噪第 $$i+1$$ 块，VAE 在另一个 stream 上解码第 $$i$$ 块，用 event 同步；式 (4) 就是为这件事 | 稳态从 $$t_{\text{dit}}+t_{\text{vae}}$$ 降到 $$\max(\cdot)$$ |
| 5 | **KV Cache 预分配与环形布局** | 预先分配固定大小的 sink + 窗口缓冲，按块写入，滚动时不 `cat`、不重新分配；打断回滚只改指针 | 避免显存碎片和分配延迟；让 5.2 的回滚几乎免费 |
| 6 | **FlashAttention / SDPA** | 块内全注意力 + 对 KV 的注意力用融合 kernel（[高效推理第 4 节](/deep-learning/efficient-inference/#4-flashattention)） | 注意力显存与带宽 |
| 7 | **固定形状、暖机** | 启动时用静音输入跑几块，触发编译、录制 graph、分配缓冲；会话开始前完成，避免首次回复“冷启动” | 把冷启动搬到会话之前（与第 4.2 节一致） |
| 8 | **GPU 内编码** | NVENC 直接吃 GPU 上的 NV12 / RGB 帧，避免 GPU → CPU → GPU 的拷贝；用 NVIDIA 的编码库或 GStreamer / FFmpeg 的 NVENC 路径 | 方案 3 里省去几毫秒到十几毫秒的拷贝 |
| 9 | **编码参数** | 低延迟预设、关 B 帧、小 GOP 或按需 IDR、固定码率上限；不要因打断重配编码器 | 编码延迟 10–25 ms 的前提 |
| 10 | **算力隔离** | 如果本地同时跑 LLM / TTS：给 Avatar 最高 stream 优先级，限制其他模型的并发和 batch；或把它们放 CPU / 云端 | 防止 320 ms 的预算被抢占 |

### 9.1 编排框架：别自己写 WebRTC

管线的“胶水”（音频采集、VAD、轮次管理、打断、WebRTC 传输）不要从零写：

- **Pipecat**：Python 的流式管线框架，把 VAD、ASR、LLM、TTS、传输组件串成 frame 流，内置打断处理和 Smart Turn 语义端点模型，很适合做路线 A 的编排 [[7]](#ref-7)；
- **LiveKit Agents**：基于 LiveKit（WebRTC SFU）的 agent 框架，服务端是 agent 进程，客户端是标准 WebRTC，自带房间、重连、多路订阅，适合方案 3 的远程推流；
- **FastRTC**（Hugging Face）：把 WebRTC / WebSocket 音频收发封装成几行 Python，带内置 VAD 和回声处理，适合快速原型。

三者都没有“数字人视频轨”的现成实现：你需要写一个自定义的视频源，把 Avatar 的输出帧封装成它们要求的 video frame；音频进来和打断事件则可以直接用它们现有的机制，并把 5.2 的 turn id 与 KV 回滚接到它们的“打断回调”上。LLM 侧用 vLLM 或 SGLang 做本地服务（前缀缓存和连续批处理对多轮对话友好），或者直接用云端 API。

## 10. 从原型到上线的分阶段路线

把五篇文章按“先让对话跑通，再让画面跑通，最后合并”的顺序排成四个阶段。每个阶段有明确的验收指标，前一阶段不通过不要进入下一阶段。

| 阶段 | 目标 | 要做的事 | 验收 | 对应文章 |
|---|---|---|---|---|
| **Phase 1：语音 Chatbot（无画面）** | 先让“听、想、说”和打断跑通，验证目标音色 | Pipecat 或 LiveKit Agents；Silero VAD + Smart Turn；流式 ASR；云端 LLM；CosyVoice / F5-TTS / Chatterbox / Fish Speech 克隆目标音色（拿 10–60 秒干净录音做参考）；做 5.2 的 turn id 与两级打断；浏览器 AEC | 首个音频字节 < 1 s；打断后声音在约 150 ms 内停；外放不自我打断 | 本文第 3、5 节 |
| **Phase 2：定制数字人模型** | 得到能在本地 16GB GPU 上实时的、身份可定制的 Avatar | 按[开源架构篇第 9 节](/deep-learning/realtime-avatar-open-arch/#9-面向中小规模与单卡部署的选型)的分工：数据中心 GPU 上微调 Wan 2.1 1.3B 系教师、两阶段蒸馏成 4 步因果学生（含 History Corrupt、静音与倾听数据，见第 4.3 节）；本地 BF16 验证再量化到 FP8 / NVFP4 | 单块 DiT + VAE 实测 < 320 ms，最好 < 250 ms；离线喂音频口型与身份稳定 | [快速视频扩散篇](/deep-learning/fast-video-diffusion/)、[Muse 解析](/deep-learning/muse-realtime-avatar/)、[开源架构篇](/deep-learning/realtime-avatar-open-arch/)、[音频驱动口型篇](/deep-learning/audio-driven-lipsync/) |
| **Phase 3：合并与本地部署** | 把 Phase 1 的音频流接到 Phase 2 的模型，状态机跑起来 | 方案 1 或 2；视频流常驻、静音条件、KV 回滚；`torch.compile`、CUDA Graph、DiT ∥ VAE 双 stream；本地显示和音频播放；先在本机回环验证 | TTFF < 1.2 s；每块错过率 < 1%；打断“嘴停”< 150 ms、倾听画面 < 300 ms；连续对话 30 分钟身份不漂 | 本文第 4、5、7、9 节 |
| **Phase 4：远程化与产品化** | 让别人也能访问，同时不降体验 | 方案 3：服务器 GPU + NVENC + LiveKit / WebRTC；客户端 AEC 与本地打断；jitter buffer 深度调优；带宽与分辨率的降级策略；多路并发与监控（P50 / P95 的 TTFF、错过率、打断时延）；安全：仅克隆已获授权的声音与肖像、加显式的 AI 标识 / 水印 | 同城 TTFF 比本地增加 < 150 ms；P95 卡顿可接受；监控面板有三个核心指标 | 本文第 6、7、8 节 |

几个排序上的经验：

- **先语音，再画面。** 对话体验的八成来自延迟和打断，而不是画质。Phase 1 就能发现 80% 的系统问题（端点、AEC、打断），而且完全不占 GPU；
- **先本地，再远程。** 远程只是多一层传输，先在本地确认“模型能实时、状态机正确”，出问题才好定位是模型还是网络；
- **每个阶段都先测量再优化。** 用第 8 节仿真的结构，把脚本里的假设换成实测值，每项延迟都有人负责；
- **别在 Phase 2 之前定死模型。** 微调数据要包含倾听和静音段（4.3 节），这是最容易返工的地方。

## 11. 总结

| 问题 | 结论 |
|---|---|
| 语音侧用哪条路线？ | 优先选级联流式：VAD + 语义端点 → 流式 ASR → 流式 LLM → 音色克隆的流式 TTS；Qwen-Omni / Moshi 延迟更低、能全双工，但音色和逻辑受限，作为升级路径。Unmute 本身是级联，不是端到端 |
| 状态机怎么设计？ | Idle / Listening / Speaking 三态共用同一条视频流水线与 KV Cache，只切换音频条件；训练必须见过静音与切换；Interrupted 是瞬态 |
| 视频为什么不能停？ | 避免冷启动、保持画面是活的、负载恒定；多路时降级而不是停止 |
| Barge-in 怎么做？ | turn id 广播作废五个队列；客户端本地先停（嘴停 ≈ 90 ms，与 RTT 无关）；KV 回滚到最后播放的块；两级打断防误触；AEC 必须有 |
| 放服务器会增加延迟吗？ | 会：上行 Opus 20 ms + RTT + NVENC 10–25 ms + jitter buffer 30–80 ms + 解码 10–20 ms，约 80–200 ms（同城 90–165，跨区 150–225，估算）；是整体后移，不是卡顿；服务器更快的 GPU 可以抵消一部分 |
| 为什么是 WebRTC？ | UDP 无队头阻塞、RTP 时间戳 + RTCP SR 音画同步、内置拥塞控制和 DataChannel |
| 本地 16GB GPU 怎么装？ | 1.3B Avatar（FP8）加 KV 与 VAE 约 5–6 GiB，对话模型优先走云端；本地多装模型显存够但会抢算力 |
| 单卡实时清单？ | `torch.compile`、CUDA Graph、FP8 / NVFP4、DiT ∥ VAE 双 stream、KV 预分配环形布局、预热、GPU 内编码、算力隔离 |

## 12. 自检

1. 为什么说 Unmute 不是路线 B 的代表？路线 B 里真正能“全双工”的是谁？
2. 定制数字人为什么优先选路线 A？它多出来的代价是什么？
3. 为什么 Idle、Listening、Speaking 可以共用同一个模型和 KV Cache？训练时最容易漏的是什么数据？
4. Barge-in 时，为什么用 turn id 比“依次清空五个队列”更好？
5. 为什么 $$t_{\text{stop}}$$ 与 RTT 无关，而 $$t_{\text{resume}}$$ 与 RTT 有关？
6. 为什么没有 AEC 的数字人会“自我打断”？两级打断解决了什么矛盾？
7. 用式 (3) 算：RTT = 40 ms、NVENC 12 ms、jitter buffer 50 ms、解码 15 ms 时远程推流额外增加多少？
8. 本地单卡一块 DiT 225 ms、VAE 90 ms，预算 320 ms，串行和异步分别能不能达标？余量多少？
9. 为什么 本地单卡同时装 8B LLM、TTS 和 1.3B Avatar 通常不可行，即使显存勉强装得下？
10. 为什么远程推流用 WebRTC 而不是 WebSocket 或 HLS？

<details markdown="1">
<summary>参考答案</summary>

1. Unmute 是“流式 STT + 任意文本 LLM + 流式 TTS + 语义 VAD”的级联系统；路线 B 是语音进语音出的单模型，Moshi 同时建模用户与自身两路音频，是全双工；Qwen-Omni 的 Thinker–Talker 也是端到端，但不是 Moshi 式的全双工。
2. 因为要克隆目标音色、挂自有知识库、可替换 LLM。代价是跳数多、延迟高于语音大模型，需要自己做端点、打断和多模块编排。
3. 状态切换只改变音频条件（静音或 TTS 音频），KV Cache 里是已生成的画面历史，位置轴继续滚动，所以不需要重置。训练时最容易漏的是倾听 / 静音片段以及“说话到静音”的切换数据。
4. 五个队列在不同进程、不同机器上，依次清空的延迟是各级之和，且容易漏掉在途数据导致回放旧音频；turn id 只需广播一个整数，任何环节看到旧 id 就丢，可以异步清理，不会播出旧内容。
5. $$t_{\text{stop}}$$ 由客户端本地的 VAD 与 AEC 触发，本地静音和丢弃缓冲，不经过网络；$$t_{\text{resume}}$$ 要通知服务器中止、渲染倾听块、编码和下行，所以多一个 RTT 加编解码。
6. 扬声器的声音被麦克风收回，VAD 把它当成用户开口，系统会打断自己；AEC 用播放信号估计并消去回声。两级打断解决“尽快响应”和“别被‘嗯’或咳嗽误触发”的矛盾：先可逆地降音量，持续时间或实词确认后才真正清理。
7. 式 (3) 里上行与下行各有 RTT/2，合起来是整个 RTT：$$20\,(\text{Opus}) + 40\,(\text{RTT}) + 12 + 50 + 15 = 137$$ ms。
8. 串行 $$225+90=315$$ ms，余量 5 ms（约 1.6%），实际有抖动时会错过；异步看 $$\max(225, 90)=225$$ ms，余量 95 ms（约 30%）。
9. DiT 是计算密集、需要每 320 ms 稳定完成；LLM 解码带宽密集、TTS 是碎片化 kernel，三者共享 GPU 会互相排队，挤占截止期，卡顿率上升。显存装得下不等于算力和调度满足实时。
10. WebRTC 用 UDP，丢包不会造成队头阻塞，晚到的帧直接丢；RTP 时间戳加 RTCP SR 提供音画同步；有内置拥塞控制和 DataChannel。WebSocket 基于 TCP，重传会拖住后面所有数据；HLS 的分片本身就是秒级延迟。

</details>

## 13. 要点回顾

- 数字人聊天机器人是**系统**问题：每一级流式、整条链路可被一个信号打断、视频流永远是热的。
- 路线 A（级联）适合定制数字人：可控、能挂知识库、能克隆目标音色；路线 B（Qwen-Omni、Moshi）延迟更低、能全双工，但音色与逻辑受限；Unmute 是级联，不是端到端。
- Idle / Listening / Speaking 只改变“音频条件”，KV Cache 和位置轴连续；训练必须包含静音与倾听段。
- Barge-in 用 turn id 作废五个队列、客户端先停（嘴停约 90 ms，与 RTT 无关）、KV 回滚到最后播放块；用两级打断防误触，用 AEC 防自我打断。
- 远程推流的额外延迟是 $$20+\text{RTT}+t_{\text{enc}}+t_{\text{jb}}+t_{\text{dec}}$$，约 80–200 ms；它是整体后移，不是卡顿；混合架构（云端对话 + 本地渲染）只传音频，延迟最优。
- 稳态实时条件：串行 $$t_{\text{dit}}+t_{\text{vae}}\le T_c$$，异步 $$\max(\cdot)\le T_c$$；预算边缘时异步流水线决定能不能实时。
- 本地 16GB GPU 的合理分工：独占跑 1.3B FP8 / NVFP4 Avatar，对话模型走云端；本地多装模型显存够但会抢算力。
- 单卡实时清单：`torch.compile`、CUDA Graph、FP8 / NVFP4、双 stream、KV 预分配、暖机、GPU 内编码、算力隔离。
- 路线图：Phase 1 语音 → Phase 2 定制模型 → Phase 3 本地合并 → Phase 4 远程化与产品化，每阶段先测量再进入下一阶段。
- 易错点：把 Unmute 当成端到端模型；把 NVENC 之后的 jitter buffer 当成“可以随便清空”；打断时回滚不到最后播放块导致跳帧；训练数据没有静音段；仿真里的毫秒数是假设，不是实测。
