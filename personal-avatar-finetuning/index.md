---
date: 2026-12-02 15:30:00 -0800
tags: [Diffusion, DMD, LoRA, Fine-tuning, 3DGS, "Video & Avatar"]
keywords: >-
  speaker-specific avatar, target speaker, personalized talking head, person-specific avatar, dynamic identity, speaking style, head pose style, one-to-many mapping, video diffusion LoRA, DreamBooth, DMD student fine-tuning, teacher fine-tuning then distillation, Uni-DAD, PSO pairwise sample optimization, Wan2.1 1.3B, TalkingGaussian, GaussianTalker, InsTaG, FlashAvatar, SyncTalk, GeneFace++, MimicTalk, Imitator, DiffPoseTalk, StyleTalk, LivePortrait, Ditto, Audio2Photoreal, target-speaker video data collection, constant frame rate, SyncNet, held-out evaluation, catastrophic forgetting, consumer 16GB GPU, 48–80GB training GPU.
summary: >-
  单图零样本数字人“静态很像、动态不像”的原因与解法：从条件分布和偏差-方差的角度说明单张参考图学不到目标说话人的嘴形幅度、协同发音提前量、眨眼与头部节奏；对比三条特定说话人定制路线——视频扩散底座 + 说话人专属 LoRA 微调（为什么普通 Flow Matching LoRA 会破坏 2–4 步 DMD 学生；教师微调再蒸馏 vs 蒸馏兼容的学生微调，参考 PSO 与 Uni-DAD）、说话人视频驱动的 3D 高斯头部（TalkingGaussian、GaussianTalker、InsTaG、FlashAvatar）、解耦的说话人动作风格模型 + 渲染器（MimicTalk、Imitator、DiffPoseTalk、LivePortrait / Ditto）；给出选型表、目标说话人视频采集与清洗规范（时长梯度、CFR、音画同步、内容配比与 15–20% 静音倾听）、过拟合与遗忘的防护和留出集评测，以及“48–80GB 级训练卡微调 + 单卡 16GB 消费级 GPU 推理”的路线图。附一个 CPU 几秒跑完的低秩说话人风格拟合-泛化权衡实验。
layout: note
title: "特定说话人实时数字人定制：从单图天花板到专属视频微调与动态身份"
description: "Speaker-specific (personalized) real-time avatar: why one-shot single-image avatars cannot learn the target speaker's dynamic identity (one-to-many collapse to the population mean), three speaker-specific routes (video-diffusion LoRA fine-tuning with teacher fine-tune + distillation vs distillation-compatible student tuning, speaker-specific 3D Gaussian talking heads, decoupled motion-style model + renderer), target-speaker video collection and cleaning guide, overfitting/forgetting/held-out evaluation, a 48–80GB-GPU-train / consumer-16GB-GPU-infer roadmap, and a CPU toy experiment on LoRA rank vs data duration."
---

<style>
.paf{margin:1.6em 0}
.paf svg{width:100%;height:auto;display:block}
.paf img{width:100%;height:auto;display:block}
.paf figcaption{color:#667085;font-size:.9em;margin-top:.5em;line-height:1.6}
.paf svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;fill:#202124}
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
.paf svg .curve{fill:none;stroke-width:2}
</style>

<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
 <marker id="pf-ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#202124" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="pf-ah-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#2f5d8a" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="pf-ah-w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b5651d" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="pf-ah-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#3f7a4f" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="pf-ah-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#6a4c93" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="pf-ah-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b3402f" d="M0,0 L10,5 L0,10 z"/></marker>
</defs></svg>

# 特定说话人实时数字人定制：从单图天花板到专属视频微调与动态身份

用单张照片驱动的零样本（one-shot）数字人，包括 [Muse 类单图方案](/deep-learning/muse-realtime-avatar/)，现在已经能做到“一眼看上去就是目标人物”。但只要它开口说上十几秒，就会冒出一种说不清的违和：**长相是目标人物，嘴不是**——张嘴的幅度、说“波”“坡”时嘴唇的力度、牙齿和舌头露出来的样子、皱眉和眨眼的节奏、说到重音时头怎么点，全部是训练集里成千上万人的“大众脸平均值”。

前两篇已经把实时底座（[开源实时数字人架构深挖](/deep-learning/realtime-avatar-open-arch/)）和声音怎样驱动嘴形（[音频驱动与口型同步](/deep-learning/audio-driven-lipsync/)）讲完了。这一篇回答下一个问题：**如果拥有目标说话人 10 分钟、30 分钟甚至几个小时的专属视频，怎样得到一个长相、表情、说话方式、头部运动习惯都与该说话人一致的实时数字人？** 把三条公开可查的路线——视频扩散专属微调、说话人专属 3D 高斯头部、解耦的说话人动作风格模型——逐条拆开，再讲数据怎么拍、怎样不过拟合（见[神经网络基础第 8.1 节](/deep-learning/nn-basics/#81-欠拟合过拟合与泛化)）、怎样评测，最后落到“服务器大显存卡微调 + 单卡 16GB 消费级 GPU 推理”的路线图。

## 参考资料

本文的路线调研来自公开论文和代码：说话人专属 3D 头部主要参考 TalkingGaussian [[1]](#ref-1)、GaussianTalker [[2]](#ref-2)、InsTaG [[3]](#ref-3)、FlashAvatar [[4]](#ref-4)；说话人风格迁移主要参考 MimicTalk [[8]](#ref-8)、Imitator [[9]](#ref-9)、DiffPoseTalk [[10]](#ref-10)；“微调已蒸馏模型”主要参考 PSO [[12]](#ref-12) 和 Uni-DAD [[13]](#ref-13)。正文中用 [n] 标注具体出处。**凡是来自论文摘要或官方页面的数字都标了出处；凡是作者的经验判断、估算或设计推理（例如数据时长的建议、显存估算、两种微调策略的“最优”选择）都明确写了“推断”或“估算”，没有一项是在消费级 16GB GPU 或 48–80GB 训练卡上实测的。** 部分较新的论文（AnyTalk、ID-LoRA、Uni-DAD）仅核对了摘要和方法概述，没有复现，也用括号标明了。

- <a id="ref-1"></a>**[1] TalkingGaussian**：Jiahe Li 等. *TalkingGaussian: Structure-Persistent 3D Talking Head Synthesis via Gaussian Splatting*. ECCV 2024. [arXiv:2404.15264](https://arxiv.org/abs/2404.15264)。用形变而不是改外观来表示面部运动，并把脸和口腔拆成两个分支。
- <a id="ref-2"></a>**[2] GaussianTalker**：Hyunsoo Cha 等. *GaussianTalker: Speaker-specific Talking Head Synthesis via 3D Gaussian Splatting*. ACM MM 2024. [arXiv:2404.14037](https://arxiv.org/abs/2404.14037)。把高斯绑定到 3D 人脸模型，摘要称 RTX 4090 上渲染 130 FPS。
- <a id="ref-3"></a>**[3] InsTaG**：Jiahe Li 等. *InsTaG: Learning Personalized 3D Talking Head from Few-Second Video*. CVPR 2025. [arXiv:2502.20387](https://arxiv.org/abs/2502.20387)。身份无关预训练 + 运动对齐自适应，把个人所需视频压到“几秒”量级。
- <a id="ref-4"></a>**[4] FlashAvatar**：Jun Xiang 等. *FlashAvatar: High-fidelity Head Avatar with Efficient Gaussian Embedding*. CVPR 2024. [arXiv:2312.02214](https://arxiv.org/abs/2312.02214)。摘要称几分钟从短单目视频重建，消费级 GPU 上 300 FPS 渲染。
- <a id="ref-5"></a>**[5] SyncTalk**：Ziqiao Peng 等. *SyncTalk: The Devil is in the Synchronization for Talking Head Synthesis*. CVPR 2024. [arXiv:2311.17590](https://arxiv.org/abs/2311.17590)。NeRF 路线的个人头部：Face-Sync、Head-Sync Stabilizer（头姿）、Portrait-Sync（头发与躯干）。
- <a id="ref-6"></a>**[6] GeneFace++**：Zhenhui Ye 等. *GeneFace++: Generalized and Stable Real-Time Audio-Driven 3D Talking Face Generation*. 2023. [arXiv:2305.00787](https://arxiv.org/abs/2305.00787)。“通用音频到动作模型 + 个人渲染器”的代表。
- <a id="ref-7"></a>**[7] GAGAvatar**：Xuangeng Chu, Tatsuya Harada. *Generalizable and Animatable Gaussian Head Avatar*. NeurIPS 2024. [arXiv:2410.07971](https://arxiv.org/abs/2410.07971)。单图前馈预测高斯，属于“零样本”阵营，用来对照个人优化方法。
- <a id="ref-8"></a>**[8] MimicTalk**：Zhenhui Ye 等. *MimicTalk: Mimicking a Personalized and Expressive 3D Talking Face in Minutes*. NeurIPS 2024. [arXiv:2410.06734](https://arxiv.org/abs/2410.06734)。人无关底座 + LoRA 的静动混合自适应，加“上下文风格化”音频到动作模型；摘要称适配约 15 分钟、比人相关方法快 47 倍。
- <a id="ref-9"></a>**[9] Imitator**：Balamurugan Thambiraja 等. *Imitator: Personalized Speech-driven 3D Facial Animation*. ICCV 2023. [arXiv:2301.00023](https://arxiv.org/abs/2301.00023)。在大数据上训风格无关先验，再用短视频优化个人说话风格；引入双唇音损失保证闭唇。
- <a id="ref-10"></a>**[10] DiffPoseTalk**：Zhiyao Sun 等. *DiffPoseTalk: Speech-Driven Stylistic 3D Facial Animation and Head Pose Generation via Diffusion Models*. SIGGRAPH 2024. [arXiv:2310.00434](https://arxiv.org/abs/2310.00434)。扩散 + 从短参考视频提取风格向量，风格里包含头姿。
- <a id="ref-11"></a>**[11] 说话人动作与渲染的其他工作**：StyleTalk（[arXiv:2301.01081](https://arxiv.org/abs/2301.01081)，参考视频控制说话风格）、LivePortrait（[arXiv:2407.03168](https://arxiv.org/abs/2407.03168)，隐式关键点驱动的高效肖像动画）、Ditto（[arXiv:2411.19509](https://arxiv.org/abs/2411.19509)，动作空间扩散 + 流式实时）、Audio2Photoreal（[arXiv:2401.01885](https://arxiv.org/abs/2401.01885)，对话手势与全身，需要多视角采集的数据集）。
- <a id="ref-12"></a>**[12] PSO**：Zichen Miao 等. *Tuning Timestep-Distilled Diffusion Model using Pairwise Sample Optimization*. ICLR 2025. [arXiv:2410.03190](https://arxiv.org/abs/2410.03190)。明确指出：用朴素扩散目标微调时间步蒸馏模型会得到模糊、退化的输出。
- <a id="ref-13"></a>**[13] Uni-DAD**：Yara Bahram 等. *Uni-DAD: Unified Distillation and Adaptation of Diffusion Models for Few-step Few-shot Image Generation*. 2025. [arXiv:2511.18281](https://arxiv.org/abs/2511.18281)。单阶段把“蒸馏”和“适配”合在一起：双域 DMD + 多头 GAN；只在图像生成上验证。
- <a id="ref-14"></a>**[14] DreamBooth 与 LoRA**：Nataniel Ruiz 等. *DreamBooth*. CVPR 2023. [arXiv:2208.12242](https://arxiv.org/abs/2208.12242)；Edward Hu 等. *LoRA*. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)；Dan Biderman 等. *LoRA Learns Less and Forgets Less*. 2024. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673)。先验保持、低秩更新，以及 LoRA“学得少、忘得少”的经验结论。
- <a id="ref-15"></a>**[15] AnyTalk 与 ID-LoRA**：*AnyTalk: Speech Animation for Arbitrary Characters Leveraging a Video Generation Model*（[arXiv:2608.16143](https://arxiv.org/abs/2608.16143)，对 talking-head 视频扩散模型做角色微调，只调空间层，音频嵌入置零以保住运动先验）；*ID-LoRA: Identity-Driven Audio-Video Personalization with In-Context LoRA*（[arXiv:2603.10256](https://arxiv.org/abs/2603.10256)，在 LTX-2 音视频联合扩散上做 in-context LoRA，约 3K 训练对、单卡）。仅阅读了摘要和方法概述。
- <a id="ref-16"></a>**[16] Wan-S2V 与上两篇涉及的系统**：*Wan-S2V*（[arXiv:2508.18621](https://arxiv.org/abs/2508.18621)）；AURA、LiveTalk、SoulX-FlashHead、LiveAvatar 等见[开源架构篇的参考资料](/deep-learning/realtime-avatar-open-arch/#参考资料)；DMD2（[arXiv:2405.14867](https://arxiv.org/abs/2405.14867)）。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | “又像又不像”到底缺什么；三条路线的一句话版本 |
| 2 | 符号约定 | 静态身份、动态身份、说话人数据、LoRA 秩 |
| 3 | 为什么单图学不到动态身份 | 条件分布 + 一音多动坍缩 + 偏差-方差分解 |
| 4 | 路线 A：视频扩散底座 + 专属微调 | 三类动态身份落在哪些层；为什么普通 LoRA 会毁掉 DMD 学生；教师微调→蒸馏 vs 学生上直接微调；分层 LoRA 配方 |
| 5 | 路线 B：说话人专属 3D 高斯头部 | TalkingGaussian / GaussianTalker / InsTaG / FlashAvatar；优势与短板 |
| 6 | 路线 C：说话人动作风格模型 + 渲染器 | MimicTalk / Imitator / DiffPoseTalk / LivePortrait / Ditto |
| 7 | 三条路线选型对比 | 一张表 + 混合方案 |
| 8 | 目标说话人视频采集与清洗 | 时长梯度、CFR、同步、内容配比、15–20% 静音倾听 |
| 9 | 过拟合、遗忘与评测 | 防护手段、留出集、说话人风格指标 |
| 10 | CPU 玩具实验：低秩说话人风格拟合-泛化权衡 | 10 / 60 / 600 秒 × r=1 / 4 / 16 |
| 11 | 硬件与实操路线图 | 48–80GB 级训练卡微调，消费级 16GB GPU 推理 |
| 12–14 | 总结、自检、要点回顾 | |

### 前置知识

- **LoRA**：冻结原权重，只训练低秩增量 $$BA$$。见 [LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)，以及[第 8 节的人物定制和 DreamBooth](/deep-learning/lora/#8-经典应用一人物物体风格定制)、[第 9 节的视频 LoRA](/deep-learning/lora/#9-经典应用二视频生成里的-lora)。
- **DMD 与少步蒸馏、Self-Forcing**：见[快速视频扩散篇第 4 节](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏)和[第 7 节](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样)。
- **音频如何注入、协同发音、静音与倾听、Dynamic Collapse**：见[音频驱动篇第 6–8 节](/deep-learning/audio-driven-lipsync/#6-注入-dit三种写法与多条件-cfg)。
- **开源实时数字人底座**：Wan 2.1 1.3B 系、滚动 KV Cache（见[高效推理第 3 节](/deep-learning/efficient-inference/#3-kv-cache)）、16GB 桌面显卡与服务器大显存卡的分工。见[开源架构篇第 9 节](/deep-learning/realtime-avatar-open-arch/#9-面向中小规模与单卡部署的选型)。
- **3D 高斯**：[3DGS 篇](/deep-learning/3dgs/)，尤其是[第 9.5 节的高斯 avatar](/deep-learning/3dgs/#95-数字人高斯-avatar)。

## 1. 背景

### 1.1 “又像又不像”：静态身份与动态身份

想象请一位模仿演员来扮演某位目标说话人。他化妆之后与本人几乎一模一样，这是**静态身份**：脸型、肤色、发型、五官比例。但他一开口，熟悉本人的人立刻觉得不对：本人说话时右边嘴角会先翘，说“是”的时候下巴很轻，思考时会微微皱眉再眨一下眼，强调关键词时头往右下点一下。这些是**动态身份**：同样的声音，在**目标说话人本人**身上对应的是一套独特的面部与头部运动。

单图零样本方案看到的只有一张照片。它能从照片里读出静态身份，却没有任何关于目标说话人如何运动的证据。于是它只能退回到训练集上学到的、对“所有人”的平均说法：张嘴幅度取平均、眨眼频率取平均、头部晃动取平均。这个平均值的画面往往还不难看，所以会得到一个**长相对、动起来是“大众脸”**的数字人。

### 1.2 三种补救办法

既然缺的是“目标说话人怎么动”的证据，就需要该说话人本人的视频。公开工作大致有三种用法，本文的主线就是比较它们：

1. **路线 A，让大视频模型学会该说话人。** 在视频扩散底座上用其视频训练一个 LoRA（见 [LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)），让音频到画面的整个映射偏向目标说话人。上限最高，但实时部署用的是 2–4 步的蒸馏学生（见[快速视频扩散篇](/deep-learning/fast-video-diffusion/)），微调不当会把少步能力毁掉。
2. **路线 B，直接把目标说话人“重建”成一个可驱动的 3D 头。** 用几分钟的单目视频优化一组 3D 高斯，嘴里的牙齿、舌头、皮肤纹理都来自该说话人自己的视频，渲染极快；但它只会视频里出现过的头姿范围，也没有“理解”背景和手势。
3. **路线 C，把“说话人怎么动”单独学成一个小模型。** 用其视频训练一个音频到动作的风格适配器（嘴型开合、眨眼、头点），再去驱动一个现成的渲染器。便宜、可控，但图像质量上限取决于渲染器。

### 1.3 一个最朴素的想法为什么不够：“多训几个 epoch 的单图模型”

最容易想到的做法是：拿单图零样本模型，用目标说话人的视频当训练数据继续训。这个想法对，但“怎么训”决定成败。数据很少，容易背下训练视频里的背景、光线和具体句子，换一句话嘴形就崩（过拟合）；训得太猛又会把原来泛化良好的口型能力忘掉（遗忘）；更麻烦的是，实时部署的模型是被蒸馏过的少步学生，直接用普通的扩散损失去调它，会让画面发糊、动作变僵（第 4.2 节）。本文大部分篇幅就是在解决这三类问题。

### 1.4 读完应该知道什么

读完应能说清：为什么单图在原理上学不到动态身份；三条路线各自在学什么、数据和硬件需要什么、上限和短板在哪；为什么对 DMD 学生做普通 LoRA 微调不能用，以及两条可行的微调路径；怎样采集一份“质量比时长更重要”的说话人数据；怎样设计留出集来判断模型是真的学到了该说话人的动态身份还是只背了训练视频；以及这一切怎样映射到“48–80GB 级训练卡微调、消费级 16GB GPU 推理”的具体工作流。第 10 节用一个 CPU 几秒跑完的玩具实验给出了“数据时长 × LoRA 秩”的直觉。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$a$$ | 音频条件（特征序列） | | $$(T_a, d_a)$$ |
| $$I_{\text{ref}}$$ | 参考图（单图方案的全部身份信息） | | $$(H, W, 3)$$ |
| $$s$$ | 静态身份：脸型、纹理、发型等 | | 隐变量 |
| $$d$$ | 动态身份：嘴形幅度、协同发音提前量、眨眼与头部节奏等 | | 隐变量 |
| $$m_{1:T}$$ | 面部与头部运动序列（嘴型、表情、头姿） | `Y` | $$(T, C)$$ |
| $$\mathcal D_p$$ | 某人 $$p$$ 的目标说话人视频数据，时长 $$T_p$$ 秒 | | |
| $$W_0$$ | 预训练（“大众”）权重 | `W0` | $$(C, D)$$ |
| $$\Delta W = BA$$ | LoRA 增量，秩 $$r$$ | `B, A` | $$(C, r),(r, D)$$ |
| $$r$$ | LoRA 秩 | `r` | 标量 |
| $$\sigma^2$$ | 说话人数据的观测噪声方差 | `NOISE**2` | 标量 |
| $$N$$ | 训练帧数，$$N = \text{FPS}\cdot T_p$$ | | 标量 |
| $$\mathcal E_{\text{in}},\ \mathcal E_{\text{unseen}}$$ | 说话人风格误差（已见音素）、未见音素误差，通用模型 = 1 | | 标量 |

## 3. 为什么单图学不到动态身份

### 3.1 条件分布：单图只给 $$p(x\mid s)$$，不给 $$p(m\mid a, d)$$

把一段说话视频 $$x$$ 的生成拆成“静态”和“动态”两部分。一个人说同一句话，在画面上由静态身份 $$s$$（长相）和动态身份 $$d$$（怎么动）共同决定：

$$
p(x \mid a, p) \;=\; \int p(x \mid a, s_p, d)\, p(d \mid p)\, \mathrm{d}d \qquad(1)
$$

<span id="eq-1"></span>

零样本方案里，条件只有音频 $$a$$ 和参考图 $$I_{\text{ref}}$$。一张图能很好地确定 $$s$$，即 $$p(s\mid I_{\text{ref}})$$ 很尖锐；但它几乎不包含关于 $$d$$ 的信息：从一张静止的脸，无从读出这个人说“波”的时候嘴唇有多用力。所以 $$p(d \mid I_{\text{ref}})\approx p(d)$$，即训练集里所有说话人的**先验**：

$$
p(x \mid a, I_{\text{ref}}) \;\approx\; \int p(x \mid a, s(I_{\text{ref}}), d)\, \underbrace{p(d)}_{\text{群体先验}}\, \mathrm{d}d \qquad(2)
$$

<span id="eq-2"></span>

式 (2) 就是“又像又不像”的数学形式：静态部分被参考图钉住，动态部分被**对群体先验做了积分**。

### 3.2 一音多动：回归到均值，或者采样出“某个陌生人”

同一个音素，不同的人嘴形不同（个人之间的差异），同一个人不同的时刻也不同（个人内部的随机性）。这是典型的**一音多动（one-to-many）**。零样本模型面对 (2) 有两种命运：

- 如果训练损失是均方式的（回归式，包括 flow matching 的条件期望，见 [Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)），预测会落在群体条件均值 $$\mathbb E_p[m\mid a]$$，嘴形偏小、动作偏平；
- 如果训练有对抗或分布匹配项（DMD、GAN），输出是从 (2) 里采出的“某个人”的运动，可能很生动，但**是随机抽到的一个陌生人，不是目标说话人**。这也是[音频驱动篇第 8.4 节](/deep-learning/audio-driven-lipsync/#84-dynamic-collapse为什么蒸馏后嘴型和动作变小)里 Dynamic Collapse 的背景：模式寻找的蒸馏会进一步把“小动作”当作最安全的模式。

<figure class="paf">
<svg viewBox="0 0 1040 330" role="img" aria-label="一音多动与群体均值">
 <text class="lbl" x="20" y="24">同一个音素 /p/（说“波”）在不同的人身上</text>
 <rect class="io" x="20" y="40" width="240" height="250" rx="10"/>
 <text class="lbl" x="140" y="62" text-anchor="middle">不同说话人的嘴部开合</text>
 <path class="curve" stroke="#2f5d8a" d="M40 250 C80 120, 130 120, 170 250 S230 240, 245 250"/>
 <path class="curve" stroke="#3f7a4f" d="M40 250 C85 190, 125 190, 165 250 S225 245, 245 250"/>
 <path class="curve" stroke="#6a4c93" d="M40 250 C70 90, 125 80, 175 250 S235 240, 245 250"/>
 <path class="curve" stroke="#b5651d" stroke-width="3" stroke-dasharray="6 4" d="M40 250 C78 150, 128 150, 170 250 S230 244, 245 250"/>
 <text class="xs" x="140" y="276" text-anchor="middle">虚线 = 群体均值（零样本落在这里）</text>
 <path class="arr" d="M270 165 H330" marker-end="url(#pf-ah)"/>
 <rect class="violet" x="340" y="60" width="300" height="110" rx="10"/>
 <text class="lbl" x="490" y="84" text-anchor="middle">单图零样本：式 (2)</text>
 <text class="sm" x="490" y="106" text-anchor="middle">p(d | 单图) ≈ p(d)，参考图没有动态信息</text>
 <text class="sm" x="490" y="126" text-anchor="middle">回归式损失 → 群体均值；分布匹配 → 随机的陌生人</text>
 <text class="sm" x="490" y="148" text-anchor="middle">结果：长相对，动作是大众脸</text>
 <rect class="green" x="340" y="190" width="300" height="100" rx="10"/>
 <text class="lbl" x="490" y="214" text-anchor="middle">说话人数据：把 p(d) 收窄到 p(d | 𝒟ₚ)</text>
 <text class="sm" x="490" y="236" text-anchor="middle">N 帧目标说话人视频 → 后验随 N 增大而集中</text>
 <text class="sm" x="490" y="256" text-anchor="middle">自由度（LoRA 秩、高斯数）要与 N 匹配</text>
 <path class="arr g" d="M640 240 H700" marker-end="url(#pf-ah-g)"/>
 <rect class="blue" x="710" y="60" width="310" height="230" rx="10"/>
 <text class="lbl" x="865" y="84" text-anchor="middle">“动态身份”包含哪些内容</text>
 <text class="sm" x="865" y="112" text-anchor="middle">① 嘴形幅度与不对称（下巴、嘴角）</text>
 <text class="sm" x="865" y="136" text-anchor="middle">② 协同发音的提前量（嘴比声音早多少）</text>
 <text class="sm" x="865" y="160" text-anchor="middle">③ 牙齿 / 舌头 / 口腔细节</text>
 <text class="sm" x="865" y="184" text-anchor="middle">④ 眨眼频率、皱眉、嘴角微表情</text>
 <text class="sm" x="865" y="208" text-anchor="middle">⑤ 头部晃动节奏与重音点头</text>
 <text class="sm" x="865" y="232" text-anchor="middle">⑥ 静音与倾听时的待机状态</text>
 <text class="xs" x="865" y="262" text-anchor="middle">①②⑤ 是低维“习惯”，③④ 要靠纹理细节</text>
</svg>
<figcaption><b>图 1　一音多动。</b> 左：同一个音素在不同的人身上有不同的开合幅度，零样本模型只能给出群体均值或随机抽到的某个陌生人；中：单图方案与说话人数据在条件信息上的区别；右：“动态身份”包含的内容。①②⑤ 属于低维“习惯”，③④ 更依赖像素细节，这对应后面不同路线和不同层的分工。</figcaption>
</figure>

### 3.3 偏差-方差分解：个人间方差是零样本的下限

设 $$m^\ast_p(a)$$ 是第 $$p$$ 个人听到音频 $$a$$ 时的真实运动，零样本模型给出所有人的条件均值 $$\bar m(a)=\mathbb E_p[m^\ast_p(a)]$$。对某个新的目标说话人 $$p$$，它的期望平方误差是

$$
\mathbb E_a\big\|m^\ast_p(a)-\bar m(a)\big\|^2 \;=\; \underbrace{\|\Delta_p\|^2}_{\text{此人偏离群体的习惯}} \qquad(3)
$$

其中 $$\Delta_p(a)=m^\ast_p(a)-\bar m(a)$$。这一项**与模型多大、训练多久无关**，因为它不是“学得不够”，而是条件里缺信息。只有拿到这个人的数据才能把它降下来。

有了说话人数据以后，如果用一个自由度为 $$k$$ 的参数化族去拟合，期望误差大致分成三项（这是经典的偏差-方差/参数估计的标准形式，不是某篇论文的结论）：

$$
\mathcal E(k, N)\;\approx\; \underbrace{b_k}_{\text{容量不足造成的偏差}} \;+\; \underbrace{\frac{\sigma^2 k}{N}}_{\text{估计方差：自由度越多、数据越少越大}} \;+\; \underbrace{\epsilon_{\text{unseen}}}_{\text{训练分布没覆盖的音素或动作}} \qquad(4)
$$

<span id="eq-4"></span>

对 LoRA，$$k=r(C+D)$$。如果把真实的习惯增量 $$\Delta W_\star$$ 做 SVD（见[数学基础第 12.4 节](/deep-learning/math-foundation/#124-svd-与低秩近似)），那么秩 $$r$$ 的最好近似的偏差 $$b_r$$ 就是被丢掉的奇异值能量 $$\sum_{i>r}s_i^2$$（Eckart–Young 定理）。式 (4) 说明了三件事：数据少时要用小的秩（第一项小一点没关系，第二项会爆）；数据多时可以放大秩；而第三项 $$\epsilon_{\text{unseen}}$$ 只能靠**数据覆盖和结构先验**（让习惯在音素之间共享）来压。第 10 节的实验把这三项都画出来了。

## 4. 路线 A：视频扩散底座 + 目标说话人视频微调

### 4.1 动态身份落在网络的哪些层

上一篇讲过，数字人的 DiT（见[DiT 篇第 3 节](/deep-learning/dit/#3-整体结构和前向过程)）里音频通过 cross-attention（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）注入，参考图通过 sink 或拼接注入（见[音频驱动篇第 6 节](/deep-learning/audio-driven-lipsync/#6-注入-dit三种写法与多条件-cfg)和[开源架构篇第 5 节](/deep-learning/realtime-avatar-open-arch/#5-参考锚点与身份注入)）。把第 1.1 节的几类“习惯”映射到网络上，是为了决定 LoRA 该插在哪里。以下是作者的**推断**，不是某篇论文的结论，需要用第 9 节的评测去验证：

| 动态身份 | 主要由哪里决定 | 建议的微调对象 |
|---|---|---|
| 嘴形幅度、协同发音提前量、说话时的节奏 | 音频到运动的映射 | **Audio Cross-Attn**（Q、K、V、O）及其前后的 adaLN / 投影 |
| 牙齿、舌头、嘴唇纹理、皮肤细节、脸部不对称 | 空间细节的生成 | **空间 Self-Attn**、FFN 与 VAE 解码器（可选） |
| 头部晃动、点头、眨眼与微表情的节奏 | 帧间的运动连贯性 | **时间 Self-Attn**（或 3D 注意力里的时间部分） |
| 静音与倾听的待机状态 | 无音频或弱音频时的先验 | 同上，并在数据里保证 15–20% 的此类片段（第 8 节） |

对照 AnyTalk（[arXiv:2608.16143](https://arxiv.org/abs/2608.16143)，仅阅读了摘要和方法概述 [[15]](#ref-15)）：它为了让模型学会一个新角色的外观，只微调空间层，并把音频嵌入置零以保住底座的运动先验。这说明“空间层学长相、音频层学运动”的分工在公开工作里确有先例；特定说话人定制的需求更进一步，要让**运动层**也向本人偏移，因此 Audio Cross-Attn 和时间层也要参与训练，随之而来的就是遗忘和过拟合风险（第 9 节）。

### 4.2 为什么普通 Flow Matching LoRA 会破坏 DMD 学生

实时系统部署的是 2–4 步的蒸馏学生（见[快速视频扩散篇第 4 节](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏)）。直觉上，“再用一点视频训练它”，就是个普通的 LoRA，对吗？不对，原因有三层：

**(a) 训练目标变了。** DMD 训练出来的学生不是在做回归，而是被训练成“它采出的样本分布要匹配教师分布”：每个推理时间步 $$t_k$$（例如 4 步的 1.0、0.75、0.5、0.25）上，网络输出的是一个**尖锐的样本**。而 Flow Matching 的损失（见 [Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)）

$$
\mathcal L_{\text{FM}}=\mathbb E_{t,\,x_0,\,\epsilon}\big\|v_\theta(x_t,t)-(\epsilon-x_0)\big\|^2,\quad x_t=(1-t)x_0+t\epsilon \qquad(5)
$$

<span id="eq-5"></span>

的最优解是条件期望：$$\hat x_0(x_t,t)=\mathbb E[x_0\mid x_t]$$。在 $$t$$ 接近 1（噪声很大）时，它是一张被平均掉的脸。多步采样可以靠后面的步骤把细节补回来；**只有 2–4 步的学生没有这个机会**。PSO 论文 [[12]](#ref-12) 的结论直接对应这一点：用朴素扩散目标微调时间步蒸馏模型，会得到模糊、退化的输出。

**(b) 学生是在“它自己的采样轨迹”上被校准的。** 少步学生的每一步输入分布是前一步输出重新加噪的分布，与教师多步轨迹的中间状态不同。普通微调通常在**随机时间步**上加噪训练，学生既没见过这些输入，又会让原本校准好的那几个时间步的输出偏掉。

**(c) 对视频数字人，模糊变成“动作变僵”。** 回归式目标会把运动也平均掉，这就是[音频驱动篇第 8.4 节](/deep-learning/audio-driven-lipsync/#84-dynamic-collapse为什么蒸馏后嘴型和动作变小)里的动态坍缩，而且说话人数据只有几十分钟，更容易被模型当成“背景一致、动作很少”的静态分布。

所以结论是：**别把实时学生当作可以随便 LoRA 的普通扩散模型**。公开可核实的相关结论有：PSO 的实验里，把一个 DMD2 LoRA 直接加到另一个微调过的 SDXL 模型上，质量还略低于原 DMD2 基线 [[12]](#ref-12)（图像模型，没有视频数字人的直接实验）。有两条可行的路。

### 4.3 策略 ①：教师微调 → 再做轻量蒸馏

<figure class="paf">
<svg viewBox="0 0 1040 380" role="img" aria-label="两种专属微调策略">
 <text class="lbl" x="20" y="24">策略 ①　教师微调 → 轻量蒸馏（质量上限最高，算力需要服务器卡）</text>
 <rect class="io" x="20" y="40" width="130" height="64" rx="8"/><text class="sm" x="85" y="68" text-anchor="middle">目标说话人视频</text><text class="xs" x="85" y="86" text-anchor="middle">+ 通用数据（防遗忘）</text>
 <path class="arr" d="M150 72 H190" marker-end="url(#pf-ah)"/>
 <rect class="blue" x="194" y="40" width="190" height="64" rx="8"/><text class="lbl" x="289" y="66" text-anchor="middle">多步教师 + 专属 LoRA</text><text class="xs" x="289" y="86" text-anchor="middle">Flow Matching 损失，30–50 步采样</text>
 <path class="arr" d="M384 72 H424" marker-end="url(#pf-ah)"/>
 <rect class="warm" x="428" y="40" width="210" height="64" rx="8"/><text class="lbl" x="533" y="66" text-anchor="middle">蒸馏：回归 + DMD</text><text class="xs" x="533" y="86" text-anchor="middle">以专属教师为 real score，从通用学生起步</text>
 <path class="arr" d="M638 72 H678" marker-end="url(#pf-ah)"/>
 <rect class="green" x="682" y="40" width="190" height="64" rx="8"/><text class="lbl" x="777" y="66" text-anchor="middle">个人 2–4 步学生</text><text class="xs" x="777" y="86" text-anchor="middle">FP8 / 单卡 16GB 部署</text>
 <text class="xs" x="20" y="126">+ 动态身份上限高（教师的运动先验未被压扁）　+ 与现有蒸馏配方完全一致　− 要再跑一次 DMD（数百到上千步量级，需 80GB 级训练卡，推断）</text>
 <text class="lbl" x="20" y="176">策略 ②　在学生上直接做蒸馏兼容的微调（更省，但上限和稳定性要实测）</text>
 <rect class="io" x="20" y="192" width="130" height="64" rx="8"/><text class="sm" x="85" y="220" text-anchor="middle">目标说话人视频</text><text class="xs" x="85" y="238" text-anchor="middle">+ 学生自己的采样（回放）</text>
 <path class="arr" d="M150 224 H190" marker-end="url(#pf-ah)"/>
 <rect class="blue" x="194" y="192" width="190" height="64" rx="8"/><text class="lbl" x="289" y="218" text-anchor="middle">专属 LoRA 教师</text><text class="xs" x="289" y="238" text-anchor="middle">小步数、只做 score 提供者</text>
 <path class="arr" d="M384 224 H424" marker-end="url(#pf-ah)"/>
 <rect class="warm" x="428" y="192" width="270" height="64" rx="8"/><text class="lbl" x="563" y="218" text-anchor="middle">学生 LoRA：保持 DMD + GAN 损失</text><text class="xs" x="563" y="238" text-anchor="middle">只调 Audio Cross-Attn + 空间 Attn；加真值回归锚定</text>
 <path class="arr" d="M698 224 H738" marker-end="url(#pf-ah)"/>
 <rect class="green" x="742" y="192" width="180" height="64" rx="8"/><text class="lbl" x="832" y="218" text-anchor="middle">个人 2–4 步学生</text><text class="xs" x="832" y="238" text-anchor="middle">通用学生权重不变，可热插拔</text>
 <text class="xs" x="20" y="278">依据：PSO 说明朴素扩散损失会毁少步学生 [12]；Uni-DAD 在图像上验证了“双域 DMD + 多头 GAN”的单阶段适配 [13]。把它们搬到音频驱动视频上是本文的设计推断，没有公开验证。</text>
 <rect class="red" x="20" y="300" width="1000" height="60" rx="8"/>
 <text class="lbl" x="520" y="324" text-anchor="middle">不要这样做：对 DMD 学生用随机时间步的普通 Flow Matching 损失 + LoRA</text>
 <text class="xs" x="520" y="344" text-anchor="middle">目标最优解是条件期望，少步学生没有后续步骤来补细节 → 发糊、动作变僵、Dynamic Collapse 加剧</text>
</svg>
<figcaption><b>图 2　两条可行的专属微调策略，以及要避开的一条。</b> 策略 ①：先微调多步教师，再用它做 real score 蒸馏出专属学生；策略 ②：保留蒸馏的目标形式（DMD、GAN 与真值锚定），只在学生的特定层上加低秩适配。红框是本节要避免的做法。</figcaption>
</figure>

策略 ① 本质上就是“用专属教师重新走一遍蒸馏配方”。好处是：**教师没被少步约束，可以放心用标准 Flow Matching + LoRA 学目标说话人的静态与动态身份**；然后用[开源架构篇第 9.3 节](/deep-learning/realtime-avatar-open-arch/#93-在-13b-系里选什么设计)里 AURA 的两阶段配方（先在教师 ODE 轨迹上回归，再 DMD）把专属教师压成学生。个人的动态身份被写进教师的分布里，DMD 的“分布匹配”正好把它忠实搬进学生。

一个重要的省算力技巧（**推断**）：学生不必从随机初始化开始。可以从通用学生的权重起步，只训练 LoRA 或少数层，把 DMD 里的 real score 换成专属教师。这样蒸馏步数可以比从零蒸馏短得多。不过这条捷径没有公开论文做过直接验证，上线前要做第 9 节的留出评测。

### 4.4 策略 ②：在学生上直接做蒸馏兼容微调

当没有 80GB 级训练卡的预算时，可以把适配本身也做成蒸馏。已有工作给出了几块积木：

1. **保持蒸馏目标的形状（Uni-DAD [[13]](#ref-13)）。** 它在图像上提出单阶段 pipeline：双域 DMD（让学生同时靠近**源教师**和**目标教师**的分布）+ 多头 GAN（在多个特征尺度上约束目标域真实感，摘要称有助于少样本过拟合，见[GAN 篇第 3 节](/deep-learning/generative-models-2-gan/#3-gan-原理和推导)）。对应到本文的场景：源教师 = 通用教师，目标教师 = 专属教师，GAN 判别真实的目标说话人视频片段。
2. **用学生自己的样本做参照（PSO [[12]](#ref-12)）。** 它在训练数据之外再加入从当前学生采出的参考样本，拉大“训练样本与参考样本”的相对似然间隔，既改变分布又保留少步能力。思路可迁移为：每次迭代混入一部分学生自己的 rollout，作为“不要变太远”的锚。
3. **别让低秩适配把运动压扁。** 音频驱动蒸馏的坑是 Dynamic Collapse；缓解办法是真值锚定与监控运动指标（[音频驱动篇第 8.4 节](/deep-learning/audio-driven-lipsync/#84-dynamic-collapse为什么蒸馏后嘴型和动作变小)）。说话人数据恰好提供了真值运动，可以把目标说话人视频的帧对（音频 + 真实帧）作为回归锚点，权重不要太小。
4. **只调少量层，并用低秩加正则。** “LoRA 学得少、忘得少”是 Biderman 等人的经验结论 [[14]](#ref-14)：它在代码与数学任务上比全参数微调更能保持原任务能力，但也学得更少。特定说话人定制恰好不需要学很多，需要的是低维习惯，这与第 10 节玩具实验的低秩假设一致。

策略 ② 的合成配方是：

$$
\mathcal L_{\text{student-LoRA}}=\underbrace{\mathcal L_{\text{DMD}}\big(\text{real}=\text{专属教师}\big)}_{\text{分布匹配到个人}}+\lambda_{\text{GAN}}\mathcal L_{\text{GAN}}+\lambda_{\text{reg}}\underbrace{\mathcal L_{\text{reg}}(x,a)}_{\text{目标说话人视频真值锚定}}+\lambda_{\text{kl}}\underbrace{\mathcal L_{\text{keep}}}_{\text{通用样本上与冻结学生一致}} \qquad(6)
$$

<span id="eq-6"></span>

式 (6) 是作者对上述积木的**组合设计**，各项系数没有公开经验值，需要在留出集上调。

### 4.5 两条策略怎么选

| | 策略 ① 教师微调 + 再蒸馏 | 策略 ② 学生上蒸馏兼容微调 |
|---|---|---|
| 动态身份上限 | 高：教师未被少步压缩，蒸馏时再对齐 | 中到高：取决于锚定和正则，容易偏僵 |
| 算力 | 教师 LoRA 数小时到一天量级 + DMD 阶段（80GB 级训练卡 / 多卡，推断） | 学生 LoRA + 一个专属教师（同样要先训教师 LoRA，但不需要重跑完整蒸馏） |
| 风险 | 低（与公开配方一致） | 高（公开验证只在图像上） |
| 换新数据 / 迭代 | 每次都要重跑蒸馏 | 每次重训小 LoRA，可热插拔 |
| 建议 | **主线**：第一次做特定说话人数字人先走这条 | 迭代阶段用来做快速增量，或在质量足够时作为轻量方案 |

### 4.6 同时学到嘴形、纹理和头动：一个分层配方

把前面的映射落成一个可执行的配方（**设计推断**，所有数字为起点，不是调好的值）：

| 组 | 插入位置 | 秩（起点） | 学习率（起点，推断） | 作用 |
|---|---|---|---|---|
| L-audio | Audio Cross-Attn 的 Q、K、V、O | 32–64 | 1e-4 | 嘴形幅度、协同发音提前量 |
| L-spatial | 空间 Self-Attn、FFN | 16–32 | 5e-5 | 牙齿、口腔、皮肤纹理 |
| L-temporal | 时间 Self-Attn（若有） | 16 | 5e-5 | 眨眼、头动节奏 |
| 冻结 | 文本编码器、VAE、音频编码器 | – | – | 音频编码器必须与底座一致（[音频驱动篇第 9 节](/deep-learning/audio-driven-lipsync/#9-对个人定制数字人的工程启发)） |

训练技巧：先训 L-audio 与 L-temporal，只用一半学习率训 L-spatial，防止空间层先把训练背景背下来；每个 batch 混入通用数据（第 9.1 节）。如果口腔细节仍然糊（VAE 解码器对牙齿和舌头的重建上限），可以考虑只对 VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）解码器做轻量微调，这是公开数字人工作里少见的做法，需要自己验证。

## 5. 路线 B：目标说话人视频驱动的 3D 高斯头部

### 5.1 核心思路

把目标说话人的几分钟单目视频直接当作训练集，为**这个人**优化一组 3D 高斯（见 [3DGS 篇](/deep-learning/3dgs/) 以及 [第 9.5 节的高斯 avatar](/deep-learning/3dgs/#95-数字人高斯-avatar)），并学一个从音频特征到高斯形变的映射。高斯本身存下了其长相、牙齿和口腔，音频到形变的映射直接在该说话人的视频上拟合，所以**个人性是“内置”的**，不需要通用先验去“适配”。公开的代表工作：

| 方法 | 核心做法 | 公开可核实的数字 |
|---|---|---|
| TalkingGaussian [[1]](#ref-1) | 在“持久的”高斯上施加连续形变而不是改外观；脸与口腔拆成两个分支，缓解脸-嘴运动不一致 | 摘要未给 FPS |
| GaussianTalker [[2]](#ref-2) | 高斯绑定到 3D 人脸模型；“说话人专属的运动翻译器”生成嘴部运动；说话人专属的 BlendShapes | 摘要称 RTX 4090 上 130 FPS |
| InsTaG [[3]](#ref-3) | 身份无关预训练得到通用运动先验，再做运动对齐自适应，用于少数据新身份 | 摘要标题称“几秒视频”可学 |
| FlashAvatar [[4]](#ref-4) | 高斯嵌入在参数化人脸模型表面并学习额外偏移 | 摘要称几分钟重建、消费级 GPU 300 FPS |
| SyncTalk [[5]](#ref-5) | NeRF 路线：Face-Sync + 头姿稳定器（Head-Sync Stabilizer）+ 肖像生成器 | NeRF，不是高斯，但同样是目标说话人视频拟合 |
| GAGAvatar [[7]](#ref-7) | 单图前馈预测高斯，**不是个人优化** | 列在这里是为了和“零样本”对照 |

### 5.2 为什么它天然贴近说话人本人

它的像不是靠“学到一个先验”，而是靠“重建”：

- **口腔、牙齿、舌头**：这些区域在说话人视频里被反复观测，高斯直接拟合它们（TalkingGaussian 专门为口腔建了独立分支 [[1]](#ref-1)），不会被通用模型的“平均牙齿”替代；
- **微表情、不对称**：形变场直接在说话人的帧上优化；
- **速度**：高斯光栅化本身很快（FlashAvatar 摘要称 300 FPS、GaussianTalker 摘要称 130 FPS，均为论文报告的特定显卡与设置，**未在 16GB 桌面显卡上实测**，估计在这类显卡上 30–120 FPS 是容易达到的量级，但要实测）。

### 5.3 短板

1. **头部运动风格要靠另一个模块。** 这些方法多数以音频预测嘴部和表情，头姿常常来自训练视频里的序列或一个独立的头姿预测器（SyncTalk 专门有头姿稳定器 [[5]](#ref-5)；DiffPoseTalk 则直接生成头姿序列 [[10]](#ref-10)）。想要“头部晃动习惯与说话人一致”，需要一个说话人头姿预测器，见第 6 节。
2. **大姿态外推。** 高斯只在训练视频出现过的头姿范围里可靠；转头幅度或视角明显超出训练分布就会出现空洞和拉伸。这是作者对该类方法的一般判断，来自方法的性质，不是某个具体论文的数字。
3. **背景与躯干。** 多数方法把头部和躯干/背景分开处理再合成（SyncTalk 的 Portrait-Sync Generator 就是做这件事 [[5]](#ref-5)）。要扩展到半身、手势、更换衣服与背景，远不如视频扩散自然。
4. **数据与训练。** 公开方法常用几分钟的单人单目视频；每个新身份都要训练一次（InsTaG 的价值就在于用身份无关预训练把需要的数据压到几秒量级 [[3]](#ref-3)）。

## 6. 路线 C：解耦“动作风格模型 + 个人渲染器”

### 6.1 结构

$$
a\;\xrightarrow{\;\text{Audio2Motion}(\theta_p)\;}\;m_{1:T}=(\text{表情},\text{头姿},\text{眨眼})\;\xrightarrow{\;\text{渲染器 }R\;}\;x_{1:T} \qquad(7)
$$

<span id="eq-7"></span>

把“**怎么动**”从“**长什么样**”里拆出来。左半部分学动态身份，右半部分学静态身份与画质。说话人数据可以只用于左半部分（学风格）、只用于右半部分（学外观），或两者都用。

### 6.2 公开的代表思路

- **GeneFace++ [[6]](#ref-6)**：通用的音频到运动模型（跨说话人训练），加上一个用目标说话人视频训练的 NeRF 渲染器；强调稳定与实时。个人性主要来自渲染器，运动风格偏通用。
- **MimicTalk [[8]](#ref-8)**：更接近本文的需求。人无关的 3D 底座通过 **LoRA** 适配目标说话人视频，并配“静动混合”适配流程；再加一个**上下文风格化**的音频到运动模型，从参考视频里模仿说话风格。摘要称适配在约 15 分钟内完成、比逐人训练的方法快 47 倍。它的 LoRA 做法也和本文第 4 节的思路一致：只训练插到线性层与卷积核旁的低秩矩阵，原权重冻结。
- **Imitator [[9]](#ref-9)**：先在大数据上训练“风格无关”的表情先验，再用一小段目标说话人视频优化“个人说话风格”，并加一个双唇音损失保证闭唇。这对应前文所说的“动态身份是先验上的低维偏移”。
- **DiffPoseTalk [[10]](#ref-10)**：扩散模型，从短参考视频抽取风格向量，生成的风格里**包含头姿**，是少数把“头部运动风格”放进条件里的公开工作。
- **StyleTalk（[arXiv:2301.01081](https://arxiv.org/abs/2301.01081)）** 用参考视频控制说话风格；**LivePortrait（[arXiv:2407.03168](https://arxiv.org/abs/2407.03168)）** 提供高效的隐式关键点驱动的肖像动画，运动空间可以由外部模型生成；**Ditto（[arXiv:2411.19509](https://arxiv.org/abs/2411.19509)）** 在一个现成的运动抽取器所定义的运动空间里做扩散，并优化流式实时和低首帧延迟 [[11]](#ref-11)。
- **Audio2Photoreal [[11]](#ref-11)**：对话手势与全身表情，但它依赖多视角采集的数据集，单目视频达不到同样的数据条件，仅把它当作扩展到半身手势的参考。

### 6.3 说话人风格适配器怎么做

在这条路线里，要学的东西少：嘴型开合幅度、眨眼间隔分布、头部点头的幅度与频率。可以采用 Imitator 的两阶段思路 [[9]](#ref-9)：一个跨人训练的先验 $$f_{\theta_0}$$，加上一个个人适配器：

$$
m_t = f_{\theta_0}(a_{t-p:t+f}) + g_{\phi_p}(a_{t-p:t+f},\ z_t^{\text{head}}) \qquad(8)
$$

<span id="eq-8"></span>

其中 $$g_{\phi_p}$$ 是低秩适配或小 MLP，$$z_t^{\text{head}}$$ 可以是重音与句子边界信号。实时系统里 $$p,f$$ 的取法见[音频驱动篇第 7 节](/deep-learning/audio-driven-lipsync/#7-协同发音look-ahead-与延迟-口型权衡)；说话人风格会改变协同发音的提前量，适配器在训练时要用同样的 look-ahead 窗口。

优点：数据需求小、风格可控（可以调“夸张程度”）、迭代快。缺点：渲染质量上限取决于渲染器，运动与外观之间若有不一致（运动由别的模型给，外观由说话人专属渲染器给），会出现“嘴动得对但看着假”的情况。

## 7. 三条路线选型对比

| | 路线 A：视频扩散 + 专属 LoRA | 路线 B：说话人专属 3D 高斯头 | 路线 C：风格适配器 + 渲染器 |
|---|---|---|---|
| 说话人数据需求 | 30–60 分钟较稳（推断）；短数据靠 LoRA 低秩 | 公开工作多为几分钟；InsTaG 声称可到几秒 [[3]](#ref-3) | 风格适配很少（Imitator、DiffPoseTalk 用短参考视频）；渲染器要几分钟到十几分钟（MimicTalk 约 15 分钟适配 [[8]](#ref-8)） |
| 静态相似度 | 高（有大模型先验，纹理细腻） | 很高（直接重建，牙齿口腔忠实） | 取决于渲染器：中到很高 |
| 嘴形个性化 | 高（Audio Cross-Attn 可学） | 高（映射在说话人视频上直接拟合） | 中到高（取决于适配器的秩与数据） |
| 表情与微表情 | 高，可泛化到未见表情 | 高，但限于训练视频的覆盖 | 中（取决于运动表示的维度） |
| 头部运动习惯 | 高（时间层可学） | 中：需要说话人头姿预测器 | 中到高：DiffPoseTalk 一类能显式建模 [[10]](#ref-10) |
| 大姿态、背景、手势 | **最强**：视频先验带来的泛化 | 弱 | 弱到中（取决于渲染器） |
| 本地 16GB 桌面显卡推理 | 1.3B 系 4 步 FP8 争取实时，**需实测**（见[开源架构篇第 4 节](/deep-learning/realtime-avatar-open-arch/#4-13b-与-14b真实的架构差异与硬件门槛)） | 论文称消费级 GPU 上 130–300 FPS [[2]](#ref-2)[[4]](#ref-4)，16GB 桌面显卡上应无压力（估算） | 渲染器决定：高斯或 LivePortrait 类渲染器很快；扩散渲染器较慢 |
| 扩展到半身手势 | 最容易（同一模型多条件） | 难（需要躯干与手的建模） | 难，要另加身体运动模型 |
| 训练门槛 | 高：48–80GB 级训练卡 + 蒸馏 | 低：单张消费卡即可（量级，估算） | 低到中 |
| 主要风险 | 少步微调破坏蒸馏；过拟合与遗忘 | 姿态外推与背景融合；每人重训 | 运动与渲染不一致 |

**建议（推断）：** 想要最高的“动态身份上限”和未来半身扩展，主线选路线 A（策略 ①）。想最快得到一个一眼可信、本地高帧率的头像，先做路线 B，并加一个说话人头姿预测器。两者不互斥：可以用路线 B 当作**数据工厂**——用已经高度贴近说话人的 3D 头生成各种头姿、表情的合成视频，补充给路线 A 的训练（需注意合成数据会把渲染器的缺陷带进去，第 9 节会讲怎样限制它的占比）。

## 8. 目标说话人视频的采集与清洗

“多长都行”不等于“越长越好”。大量的时间被重复的姿势、背景和同样的语气浪费，真正决定质量的是**覆盖度、同步精度和一致性**。以下建议大多来自对公开数字人训练流程的归纳和经验判断（推断），不是论文里的硬数字。

### 8.1 时长梯度

| 总时长 | 能做什么 | 说明（推断） |
|---|---|---|
| 5 分钟起步 | 路线 B 的下限；路线 C 的渲染器；路线 A 只能做很低秩的 LoRA | 音素覆盖和情绪覆盖很有限，容易背台词 |
| 10–30 分钟 | 路线 A 的低秩 LoRA 可用；路线 B 稳定 | 10 分钟约 15000 帧（25 fps） |
| **30–60 分钟（甜点）** | 路线 A 的 audio + spatial LoRA 能学到明显的个人习惯；留出集有足够样本 | 覆盖各种语速、情绪和句型；够做 10% 留出评测 |
| 数小时 | 边际收益递减：如果内容分布不增加，多出来的是重复；只在更多情绪、更多头姿、更多光照时才有用 | 多一小时同样的坐姿朗读，几乎不提升泛化 |

第 10 节的玩具实验给出了同样的直觉：训练帧数从 10 s 到 60 s，误差降得很明显；从 60 s 到 600 s，误差几乎不再下降，**受限于模型容量与数据分布，而不是时长**。

### 8.2 拍摄规范

- **机位、画幅、焦距**：固定机位，镜头与脸部大约同一高度，避免广角畸变（手机主摄 1× 或 2× 比超广角好）；横屏或竖屏统一，后续再裁成数字人的输出画幅；头部在画面里的大小尽量一致。
- **光线与背景**：同一个房间，柔和的正面光；**不要全程一个光线**，但每个光线条件下都要有足够片段，并统一在数据里打标签，否则模型会把光线当成身份的一部分（第 9 节的背景过拟合）。
- **恒定帧率（CFR）**：手机常常录出可变帧率（VFR），按“第 $$k$$ 帧 = $$40k$$ ms”处理会让音画越到后面漂移越多（[音频驱动篇第 9 节](/deep-learning/audio-driven-lipsync/#9-对个人定制数字人的工程启发)）。拍完先用 ffmpeg 转成 25 或 30 fps 的 CFR，**再**从转好的文件里提取音频：

```bash
ffmpeg -i raw.mov -vf "fps=25" -vsync cfr -c:v libx264 -crf 14 -pix_fmt yuv420p -c:a aac -ar 48000 clean_25fps.mp4
ffmpeg -i clean_25fps.mp4 -vn -ac 1 -ar 16000 clean_16k.wav
```

- **麦克风**：用领夹或固定距离的话筒，避免蓝牙耳机（延迟不稳定）；底噪和混响会被音频编码器当成特征，录音条件要和上线时尽量一致。
- **音画同步校准**：开头拍一次手（视频里手掌合拢的帧与音频里的瞬态峰值对齐），用来估计整体偏移；之后对每个片段用 SyncNet 偏移搜索（见[音频驱动篇第 8.1 节](/deep-learning/audio-driven-lipsync/#81-syncnetlse-d-与-lse-c)）做二次检查，**超过一帧的片段校正或丢弃**。

### 8.3 内容分布配比

| 内容 | 建议占比（推断） | 目的 |
|---|---|---|
| 正常语速对话（自由讲述、回答问题） | 40–50% | 主体分布：与上线场景最接近 |
| 朗读音素均衡的文本（中文覆盖声母韵母、含儿化与轻声；中英混说就加英文） | 10–15% | 覆盖全音素，防止未见音素口型崩坏（第 10 节实验里 $$\mathcal E_{\text{unseen}}$$ 的来源） |
| 不同情绪与语气：开心、严肃、思考、强调、疑问 | 15–20% | 动态身份里的“表情幅度”随情绪变化 |
| **静音、倾听、眨眼、点头、思考**：嘴闭着，看着镜头 | **15–20%** | 决定对话数字人待机和“倾听用户说话”时像不像目标说话人（[音频驱动篇第 7.5 节](/deep-learning/audio-driven-lipsync/#75-静音与倾听状态)） |
| 头部大幅度动作：转头、低头、看向两侧 | 5–10% | 给姿态覆盖范围，减小路线 B 的外推问题 |

**倾听片段要特别重视。** 对话机器人大部分时间是在待机或听用户说话，如果数据里全是在讲话，模型会在静音时嘴巴微动不止，或者表情冻结。倾听片段要包括：自然眨眼、轻微点头、偶尔的微笑、换气。

### 8.4 清洗清单

1. 统一成 CFR、统一分辨率与色彩空间；
2. 切成 5–15 秒的片段，**按“句子或自然停顿”切，不要在词中间切**；
3. 人脸检测与关键点过滤：丢掉被遮挡（手挡嘴、侧脸过大）、模糊、闭眼过长的帧；
4. 音画偏移估计，丢弃偏移大于一帧的片段；
5. 响度归一化与底噪检查；
6. **按“说话 / 静音 / 情绪”打标签**，用于第 9 节的采样配比；
7. 切分训练 / 验证 / 留出集时按**片段**和**句子**切，不要按帧随机切（相邻帧几乎一样，会造成评测泄漏）。

## 9. 过拟合、遗忘与评测

### 9.1 专属微调最容易踩的坑

| 现象 | 原因（推断） | 防护 |
|---|---|---|
| 换一个背景或光线，脸就崩或颜色变 | 模型把背景和光线当成身份的一部分 | 采集时变化光线；训练时背景增广（抠背景或随机色彩/曝光）；只在人脸区域加权损失；正则数据混训 |
| 训练台词里的词嘴形完美，新词口型崩坏 | 对训练音频过拟合；未见音素没有被覆盖（式 (4) 第三项） | 音素均衡文本；LoRA 低秩（习惯在音素之间共享）；更强的音频增广（加噪、变速）；早停 |
| 动作变僵，表情少 | 回归式损失把运动平均掉；Dynamic Collapse | 真值锚定；监控运动指标（ExpVar、头速度）；降低 LoRA 学习率；见[音频驱动篇第 8.4 节](/deep-learning/audio-driven-lipsync/#84-dynamic-collapse为什么蒸馏后嘴型和动作变小) |
| 通用能力退化：对 TTS 声音不准、对别人的声音嘴型怪 | 灾难性遗忘；音频分支被个人声音带偏 | 每个 batch 混入 20–30% 通用数据（推断）；LoRA 而非全参数 [[14]](#ref-14)；用 TTS 合成的语音做增广 |
| 画面发糊、细节差（学生上） | 普通扩散损失破坏少步学生 | 第 4.2–4.4 节 |

**正则数据混训**的做法：每个 batch 里 $$\alpha$$ 比例（起点 20–30%，推断）来自通用数据（任何授权清晰的开放说话视频，或由冻结的底座自己生成的样本，即 PSO 与 DreamBooth 里“先验保持”的思路 [[12]](#ref-12)[[14]](#ref-14)）。

**早停**：每隔固定步数在留出集上评测（见 9.2），用“说话人风格指标最优”而不是“训练损失最低”来选 checkpoint。训练损失会一路降到背下训练视频。

### 9.2 评测：留出 10% 未见语音

1. **留出集**：每个情绪与场景各留一部分**完整的句子**（总量约 10%）；再额外留一些**训练中没有出现过的音素组合或词**（例如念一段全新的绕口令）和**其他人的声音**（TTS 或其他说话人的录音），测泛化。
2. **同步**：LSE-D / LSE-C（[音频驱动篇第 8.1 节](/deep-learning/audio-driven-lipsync/#81-syncnetlse-d-与-lse-c)），用来筛错位，不当自然度指标。
3. **身份**：ArcFace 余弦相似度（CSIM），与说话人的真实视频帧比较。
4. **动态自然度与说话人风格**（本文建议的组合，推断）：在留出集的真实视频与生成视频上，分别提取下面的统计量，比较分布距离：
   - 嘴部开合幅度的分布（均值、方差、分位数）；
   - 眨眼间隔分布（或每分钟眨眼次数）；
   - 头部角速度的分布与功率谱；
   - 静音段的嘴部运动幅度（应接近 0）。

   对每个统计量计算归一化距离，例如把通用模型的距离定为 1：

$$
\mathcal E=\frac{\mathrm{dist}(\text{个人模型},\ \text{真实})}{\mathrm{dist}(\text{通用模型},\ \text{真实})} \qquad(9)
$$

<span id="eq-9"></span>

   这正是第 10 节实验里用的定义。$$\mathcal E<1$$ 说明比通用模型更像本人，$$\mathcal E\approx1$$ 说明什么也没学到。
5. **盲测**：把真实片段和生成片段随机混在一起，请熟悉目标说话人的评审者判断，是最贴近目标的评测。
6. 评测时用**与训练一致的预处理与采样设置**，并用**多个随机种子**，因为少步学生的方差较大。

## 10. CPU 玩具实验：低秩说话人风格的拟合-泛化权衡

[personal_style_sim.py](https://github.com/chaowang15/deep-learning/blob/main/code/avatar/personal_style_sim.py) 只用 numpy 和 matplotlib，18 秒左右跑完（普通 CPU 上），**它演示的是机制，不复现任何论文**。设定如下：

- **世界**：20 个音素，每个音素有一个 6 维“发音特征”嵌入；输入是 8 帧窗口（含 2 帧的协同发音提前）的 one-hot、发音特征和重音标记，输出 24 个运动通道（12 嘴型、8 表情、4 头部）。
- **通用模型**：群体均值映射 $$W_0$$。
- **某个人**的真实映射 $$W_\star=W_0+\Delta W_{\text{habit}}+Q$$：嘴型幅度放大 1.4 倍、协同发音提前一帧、重音时点头，另外有一些**只属于某些音素的小怪癖** $$Q$$（不能迁移到其他音素）。习惯增量 $$\Delta W_{\text{habit}}$$ 的 SVD 前 4 个方向占 82% 能量，前 8 个占约 100%（脚本打印）。
- **专属微调**：冻结 $$W_0$$，训练 $$\Delta W=BA$$（秩 $$r=1,4,16$$）或全参数 $$\Delta W$$，数据是该人 10 / 60 / 600 秒的带噪合成片段（25 fps，噪声标准差 1.0，3 个随机种子）。
- **指标**：式 (9) 的归一化误差，通用模型 = 1.0。$$\mathcal E_{\text{in}}$$：留出的语音，音素见过；$$\mathcal E_{\text{unseen}}$$：训练中完全没出现的 4 个音素。

<figure class="paf">
<img src="/deep-learning/assets/personal-avatar-finetuning/personal_lora_tradeoff.png" alt="LoRA rank versus personal data duration: in-person and unseen-phoneme error">
<figcaption><b>图 3　说话人风格误差随数据时长与 LoRA 秩的变化。</b> 横轴为说话人数据时长（对数），纵轴为归一化说话人风格误差，虚线 1.0 为通用零样本模型。左：留出语音、音素见过；右：训练中从未出现的音素。误差棒为 3 个随机种子的标准差。</figcaption>
</figure>

脚本打印的数字（均值，3 个种子）：

| 数据时长 | 模型 | $$\mathcal E_{\text{in}}$$ | $$\mathcal E_{\text{unseen}}$$ |
|---|---|---|---|
| 10 s | LoRA r=1 | 0.652 | 0.801 |
| 10 s | LoRA r=4 | **0.267** | **0.374** |
| 10 s | LoRA r=16 | 0.434 | 0.458 |
| 10 s | 全参数 | 0.514 | 0.498 |
| 60 s | LoRA r=1 | 0.618 | 0.778 |
| 60 s | LoRA r=4 | 0.165 | 0.272 |
| 60 s | LoRA r=16 | **0.061** | **0.218** |
| 60 s | 全参数 | 0.074 | 0.232 |
| 600 s | LoRA r=16 | 0.024 | 0.199 |
| 600 s | LoRA r=4 | 0.153 | 0.277 |

分析：

1. **所有曲线都低于 1.0**：只要有说话人数据，哪怕 10 秒的低秩 LoRA 也能把“通用模型的习惯误差”减掉一半以上（r=4：$$\mathcal E_{\text{in}}=0.27$$）。这是第 3.3 节式 (3) 的反面：说话人数据把条件缺失的信息补回来了。
2. **10 秒时出现了清晰的过拟合**：r=16 和全参数的 $$\mathcal E_{\text{in}}$$ 反而比 r=4 差。手算原因：10 s = 250 帧 × 24 输出 = 6000 个标量目标，全参数有 24×216 = 5184 个自由参数，几乎在“插值”噪声；r=16 约 16×(24+216)=3840；r=4 只有 960。式 (4) 的方差项 $$\sigma^2 k/N$$ 在小 $$N$$、大 $$k$$ 时占主导。
3. **60 秒后容量变成瓶颈**：r=1 仍然停在 0.6 附近，因为习惯有近 8 个方向（偏差项 $$b_r$$）；r=16 和全参数把 $$\mathcal E_{\text{in}}$$ 降到 0.06 以下。**从 60 s 到 600 s，曲线几乎不再动**：多出来的是同一分布下的重复。这就是“30–60 分钟是甜点”的直觉来源（第 8.1 节）。
4. **未见音素是更难的指标**：同样的模型，$$\mathcal E_{\text{unseen}}$$ 普遍高于 $$\mathcal E_{\text{in}}$$。因为个人“小怪癖” $$Q$$ 只存在于训练中见过的音素上，**无法迁移**；只有共享的低维习惯（嘴型幅度、提前量、点头）才能泛化到未见音素。数据再多（600 s），$$\mathcal E_{\text{unseen}}$$ 也只降到 0.2 附近，**全参数不比 r=16 好，在 10 s 时甚至更差**。
5. **习惯是分通道的**：脚本还打印了 r=4、60 s 的分组误差（$$\mathcal E_{\text{in}}/\mathcal E_{\text{unseen}}$$）：嘴型 0.21 / 0.36，头部 0.04 / 0.06。表情组 0.97 / 1.04 接近 1，是因为这个玩具里没有给表情通道设计个人习惯，所以没有东西可学，不要把它当作结论。头部通道的习惯只有一条“重音点头”的 rank-1 结构，所以低秩就能学得很好；这对应真实系统里“头部风格是低维的”这一假设，但**它是人为构造的玩具，没有被真实数据验证**。

局限：这是一个**线性**模型；真实网络里 LoRA 作用在非线性 DiT 上，噪声不是各向同性高斯，个人习惯也不是严格低秩。此外，玩具里的“未见音素”只靠共享的发音特征泛化，真实系统里靠预训练学到的更丰富的音素表示，泛化会更好。但**“小数据用小秩、习惯要共享、评测要分已见与未见”**这三条在真实训练里同样适用。

## 11. 硬件与实操路线图

### 11.1 分工

| 阶段 | 做什么 | 硬件（推断） |
|---|---|---|
| 采集与清洗 | 第 8 节 | 笔记本或本地 16GB 桌面显卡 |
| 路线 B 快速原型 | 训练说话人专属 3D 高斯头，试出“像不像”的下限 | 消费级 16GB GPU 或服务器单卡 |
| 路线 A 教师微调 | Wan 2.1 1.3B 系双向音频教师 + 专属 LoRA（audio / spatial / temporal 分组） | 服务器大显存卡（48–80GB 级）；1.3B 的全参数训练状态约 20.8 GB（[开源架构篇第 9.2 节](/deep-learning/realtime-avatar-open-arch/#92-为什么选-wan-21-13b-系)），LoRA 更轻 |
| 蒸馏（策略 ①）或学生微调（策略 ②） | 第 4.3–4.4 节 | 80GB 级训练卡一至多张（估算） |
| 导出与量化 | FP8（或 NVFP4）+ CUDA Graph + VAE 异步，见[快速视频扩散篇第 8 节](/deep-learning/fast-video-diffusion/#8-推理加速4-bit-量化cuda-graph-与融合-kernel) | 单卡 16GB 消费级 GPU |
| 评测 | 第 9.2 节，留出集 | 本地 |

### 11.2 一个可执行的迭代顺序

1. **第 1 周：数据**。按第 8 节采集 40–60 分钟：25% 自由讲述、15% 音素均衡朗读、15–20% 情绪、15–20% 静音倾听、其余头姿与光线变化。清洗、切片、打标签，留出 10%。
2. **第 2 周：基线与下限**。（a）跑一个单图零样本方案，作为“通用基线 = 1.0”；（b）训练路线 B，看牙齿、口腔与微表情的上限；（c）把两者放进第 9.2 节的评测。
3. **第 3–4 周：路线 A 教师 LoRA**。先训 L-audio + L-temporal，再逐步放开 L-spatial；每隔固定步数在留出集上评测；用“说话人风格指标”选 checkpoint。
4. **第 5 周起：学生**。策略 ①：以专属教师为 real score 蒸馏；时间不够再试策略 ②。每个学生都要在留出集上与教师比对，监控 Dyn-Deg 与嘴部幅度。
5. **部署**：16GB 桌面显卡上先 BF16（见[大规模训练第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)）验证正确性，再量化（见[高效推理第 6 节](/deep-learning/efficient-inference/#6-量化)）与 CUDA Graph，实测首帧延迟与帧率。本地算力不够时，把推理放到服务器卡并用 WebRTC 推流。

### 11.3 最小可行路径

最小可行路径：**先做路线 B**，因为它的数据要求最低、训练最短，几个小时就能看到“牙齿和嘴形像不像本人”的结果，可以立刻判断数据有没有问题（同步、背景、闭眼）；然后再决定要不要投入路线 A 的蒸馏算力。**这是工程判断，不是论文结论。**

## 12. 总结

| 问题 | 结论 | 本文位置 |
|---|---|---|
| 单图为什么“又像又不像” | 单图只给静态身份；动态身份被对群体先验积分，回归到均值或随机的陌生人；误差下限是个人偏离群体的习惯量 | 第 3 节 |
| 能不能直接 LoRA 微调实时学生 | 不能直接用普通 Flow Matching 损失：最优解是条件期望，少步学生无法补细节；PSO 指出朴素扩散目标会得到模糊退化输出 | 第 4.2 节 |
| 怎样微调才行 | ① 教师微调 + 再蒸馏（主线）；② 学生上蒸馏兼容微调（DMD + GAN + 真值锚定 + 少量层 + 低秩，需实测） | 第 4.3–4.5 节 |
| 嘴形、纹理、头动分别在哪 | Audio Cross-Attn / 空间 Attn 与 VAE / 时间 Attn（设计推断） | 第 4.1、4.6 节 |
| 路线 B | 说话人专属 3D 高斯头：口腔牙齿忠实、渲染极快；头姿风格需另配模块，姿态外推与背景弱 | 第 5 节 |
| 路线 C | 说话人风格适配器 + 渲染器：数据少、风格可控；上限取决于渲染器 | 第 6 节 |
| 数据 | 30–60 分钟是甜点；CFR、音画同步、15–20% 静音倾听、音素均衡；按句子切留出集 | 第 8 节 |
| 防过拟合与评测 | 小秩、正则混训、早停；留出已见/未见音素与别人的声音；用说话人风格归一化指标 | 第 9 节 |
| 玩具实验 | 10 s 时 r=4 最好，r=16 / 全参数过拟合；60 s 后 r=16 最好；60 s 到 600 s 几乎不再提高；未见音素受限于可共享的低维习惯 | 第 10 节 |

## 13. 自检

1. 用式 (1) 和式 (2) 解释：为什么单图方案能“静态很像”却学不到“动态像本人”？
2. 零样本模型对一个新用户的误差下限为什么与模型大小无关？
3. 为什么对 DMD 学生做普通 Flow Matching LoRA 会发糊、变僵？
4. 策略 ① 和策略 ② 的主要区别是什么？各自的风险是什么？
5. 嘴形习惯、牙齿口腔细节、头部微动，分别建议由哪些层来学？
6. 路线 B（3D 高斯头）为什么“口腔牙齿像”，但头部运动风格通常要另配模块？
7. 三条路线中，谁最容易扩展到半身手势？谁在本地 16GB 桌面显卡上最轻松？
8. 为什么 CFR 对目标说话人视频很重要？怎样检查音画同步？
9. 为什么要有 15–20% 的静音、倾听片段？
10. 玩具实验里，为什么 10 秒时 r=16 和全参数比 r=4 差，而 60 秒时反过来？
11. 为什么未见音素误差比已见音素误差更高，又为什么低秩对它更友好？
12. 设计一个留出集：要包括哪些部分？为什么要按句子而不是按帧切？

<details markdown="1">
<summary>参考答案</summary>

1. 式 (1) 里静态身份 $$s$$ 由参考图确定，但动态身份 $$d$$ 需要对 $$p(d\mid p)$$ 积分；单图几乎不含 $$d$$ 的信息，故 $$p(d\mid I_{\text{ref}})\approx p(d)$$，式 (2) 变成对群体先验的积分，输出是群体均值或随机的某个陌生人，而长相由 $$s$$ 钉住。
2. 式 (3)：误差等于此人偏离群体条件均值的量 $$\|\Delta_p\|^2$$，来自“条件里缺少个人信息”，不是容量或训练不足；只有加入此人的数据才能降低。
3. 蒸馏学生的输出是尖锐样本；Flow Matching 损失的最优解是条件期望 $$\mathbb E[x_0\mid x_t]$$，在大噪声时是平均脸；多步模型靠后续步骤补细节，2–4 步学生没有后续步骤；随机时间步训练还会偏离其自己轨迹上的输入分布；运动也被平均，加剧动态坍缩。PSO 的结论与此一致。
4. ① 先微调多步教师再蒸馏，质量上限高、与公开蒸馏配方一致，但要再跑一轮 DMD（算力大）；② 在学生上保持 DMD + GAN + 真值锚定，只调少量层的低秩适配，更省、可热插拔，但公开验证只在图像上，稳定性和上限要实测，风险是动作偏僵。
5. 嘴形幅度与提前量：Audio Cross-Attn；牙齿、口腔、皮肤纹理：空间 Self-Attn、FFN（必要时 VAE 解码器）；头部微动与眨眼：时间 Self-Attn。这是设计推断，需要用留出集验证。
6. 高斯直接在说话人的视频帧上被优化，口腔区域被反复观测，所以细节忠实；但多数方法只用音频预测嘴部与表情，头姿来自训练序列或另一个预测器，因此要个人头部风格需配 DiffPoseTalk 一类的说话人头姿模型。
7. 视频扩散（路线 A）最容易扩展到半身手势；路线 B 在 16GB 桌面显卡上最轻松，论文报告的渲染速度在 130–300 帧每秒的量级（特定显卡）。
8. 手机 VFR 视频若按固定帧间隔处理会让音画越到后面偏越多；CFR 先转换再提取音频；检查：开头拍手校准整体偏移，再用 SyncNet 偏移搜索做逐片段检查，超过一帧的片段校正或丢弃。
9. 对话系统大部分时间在待机或倾听；若数据全是说话，模型静音时会无意义地动嘴或表情冻结；倾听片段教会模型“不说话时的说话人”，包括眨眼、点头、微笑。
10. 10 s = 250 帧，参数量大的模型方差项 $$\sigma^2 k/N$$ 主导，几乎插值了噪声（5184 参数对 6000 个标量目标）；60 s 时 $$N$$ 增大，方差项缩小，容量带来的偏差项成为瓶颈，r=1 仍停在 0.6，r=16 与全参数降到 0.06 以下。
11. 个人小怪癖只存在于见过的音素上，不能迁移；能迁移的是共享的低维习惯（幅度、提前量、点头）。低秩把容量限制在共享方向上，不去背音素特定的噪声，所以泛化更好；全参数在 10 s 时未见音素误差还更差（0.50 对 0.37）。
12. 留出每个情绪与场景的完整句子（约 10%），额外加未见音素组合或新词、其他人的声音（TTS）、静音与倾听段。按句子切是因为相邻帧几乎相同，按帧随机切会让留出集与训练集泄漏，高估泛化。

</details>

## 14. 要点回顾

- **单图的天花板**：条件里只有静态身份，动态身份被对群体先验积分；零样本输出是群体均值或随机的陌生人，误差下限是个人偏离群体的习惯量，与模型大小无关。
- **动态身份是低维习惯**：嘴形幅度、协同发音提前量、点头节奏、眨眼频率，大多可用低秩或小适配器表示，因此小数据、小秩也能带来很大改善。
- **路线 A（视频扩散 + LoRA）**：上限最高、最易扩展到半身；实时学生不能用普通 Flow Matching LoRA，首选“教师微调 → 再蒸馏”，其次才是蒸馏兼容的学生微调（DMD + GAN + 真值锚定 + 少量层）。
- **路线 B（说话人专属 3D 高斯）**：口腔牙齿微表情最忠实，渲染极快；弱点是大姿态外推、背景与手势，以及需要说话人头姿预测器。
- **路线 C（风格适配器 + 渲染器）**：数据少、可控；图像上限取决于渲染器，要注意运动与外观不一致。
- **数据**：质量比时长重要，30–60 分钟是甜点，数小时边际递减；CFR、音画同步、音素均衡、15–20% 静音倾听；按句子切留出集。
- **过拟合与评测**：小秩 + 早停 + 正则混训；留出已见/未见音素与别人的声音；用归一化的说话人风格指标（通用模型 = 1）选 checkpoint。
- **易错点**：用训练损失选模型；按帧切验证集；VFR 视频未转 CFR；全程一个光线；数据里没有倾听片段；对 DMD 学生用普通扩散损失；把本文标为“推断”的配方当作已被论文验证的结论。
