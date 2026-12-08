---
date: 2026-11-27 00:05:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [Diffusion, ControlNet, Control, Stable Diffusion]
keywords: >-
  ControlNet, spatial conditioning, zero convolution, trainable copy, frozen U-Net, Canny edge, depth, pose, segmentation, control scale, classifier-free guidance, guess mode, Multi-ControlNet, Stable Diffusion 1.5, diffusers, PyTorch.
summary: >-
  ControlNet 怎么在不改动预训练扩散模型的前提下，加上边缘、深度、姿态这类空间控制：冻结原 U-Net，复制它的前半段做可训练分支，再用零初始化卷积把控制信号逐层加回去。从公式、零卷积为什么能学，到一个可运行的 Tiny ControlNet 和 FashionMNIST 上的真实训练实验（突然收敛、零初始化对比、控制强度），再到 SD 1.5 上逐层精确的 ControlNet（参数量 3.61 亿）、CFG 与 guess mode、Diffusers 的训练和推理。
layout: note
title: "ControlNet：给扩散模型加上空间控制"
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

# ControlNet：给扩散模型加上空间控制

[Stable Diffusion](/deep-learning/stable-diffusion/) 用文本告诉模型“画什么”，但很难用文字说清“画在哪、摆成什么姿势、轮廓长什么样”。ControlNet 补的就是这一块：给一张**和输出同样大小的条件图**（边缘图、深度图、人体骨架、分割图……），让生成结果在空间结构上照着它来。

它的做法可以概括成三句话：

1. **冻结**一个已经训练好的扩散 U-Net（见[神经网络基础第 4.4.2 节](/deep-learning/nn-basics/#442-u-net)），一个参数都不动；
2. 把这个 U-Net 的**前半段（编码器和中间层）复制一份**，这份拷贝是可训练的，额外接收条件图；
3. 拷贝在每个分辨率上的输出经过**零初始化的卷积**，作为残差加回冻结 U-Net 的 skip 连接和中间层。

因为第 3 步的卷积初始全为 0，刚开始训练时整个模型和原模型**完全一样**；训练只是在这个起点上，逐渐学会“按条件图修改各层特征”。下文先说明这三点的设计原因，再在一个小模型上完整训练一遍，最后给出 SD 1.5 上逐层精确的结构和实际用法。

## 参考资料

本文主要参考 ControlNet 原论文 [[1]](#ref-1) 和官方仓库 [[2]](#ref-2)，Diffusers 的训练和推理参考 [[3]](#ref-3)。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文**：Zhang, Rao, Agrawala. *Adding Conditional Control to Text-to-Image Diffusion Models*. ICCV 2023. [arxiv.org/abs/2302.05543](https://arxiv.org/abs/2302.05543)。可训练拷贝、零卷积、突然收敛、guess mode 都来自这篇。
- <a id="ref-2"></a>**[2] 官方仓库**：lllyasviel/ControlNet [github.com/lllyasviel/ControlNet](https://github.com/lllyasviel/ControlNet)。各种条件图的预处理器和 SD 1.5 的 ControlNet 权重。
- <a id="ref-3"></a>**[3] Diffusers 训练文档**：Hugging Face Diffusers: ControlNet training [huggingface.co/docs/diffusers/en/training/controlnet](https://huggingface.co/docs/diffusers/en/training/controlnet)。[第 9 节](#9-用-diffusers-训练和推理)训练和推理代码对应的官方脚本说明。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景：文字描述不了空间结构，朴素做法为什么不够，ControlNet 的思路 | 冻结原模型，旁边加一条从 0 开始的支路 |
| 2 | 符号约定 | $$z_t, t, c_{\text{text}}, c_{\text{f}}, r_i, s$$ 和对应的 Diffusers 参数名 |
| 3 | ControlNet 要解决什么问题，为什么不直接微调或拼接输入 | 原模型的能力一点不丢，同时学会听条件图 |
| 4 | 结构和公式：冻结主干 + 可训练拷贝 + 零卷积；零卷积为什么能学（含手算一遍） | 第 0 步等于原模型；零权重仍有梯度，各部分依次启动 |
| 5 | 最小实现：先用线性层验证，再在 [DDPM 篇](/deep-learning/ddpm-from-scratch/)的 Tiny U-Net 上加 ControlNet（含两张手绘结构图） | 先复制、再冻结；冻结不等于 `no_grad` |
| 6 | 实验：在 FashionMNIST 上用边缘图训练一个 ControlNet，观察“突然收敛”、零初始化的作用、控制强度 | 约 300 步后突然起飞；随机初始化起飞更晚 |
| 7 | SD 1.5 上的精确 ControlNet：条件编码器、12 + 1 个零卷积、参数量 | 3.61 亿参数，约为 U-Net 的 42% |
| 8 | 推理：control scale、CFG、guess mode、多个 ControlNet、分时段控制 | control scale 管条件图，CFG 管文本 |
| 9 | 用 Diffusers 训练和推理 | 50% 置空 prompt；条件图范围 $$[0, 1]$$ |
| 10 | 不同的条件图怎么准备 | 训练和推理用同一个预处理 |
| 11 | 相关方法 | T2I-Adapter、ControlNet-XS、IP-Adapter 等 |
| 12–14 | 总结、自检、要点回顾 | |

### 前置知识
- **扩散模型的训练和采样**：预测噪声的 MSE、DDIM 采样、CFG，见 [DDPM 从零实现](/deep-learning/ddpm-from-scratch/)（特别是[第 7 节训练](/deep-learning/ddpm-from-scratch/#7-训练)和[第 10.2 节 CFG](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）和 [DDIM 篇](/deep-learning/ddim/)。
- **U-Net 和 skip 连接**：编码器各层的特征通过 skip 送到解码器，ControlNet 的残差就加在这些 skip 上，见[神经网络基础第 4.4.2 节](/deep-learning/nn-basics/#442-u-net)和[第 4.2 节残差连接](/deep-learning/nn-basics/#42-残差连接)。
- **Stable Diffusion 与条件注入**：latent 空间里的文生图 U-Net、时间步注入与 cross-attention 文本条件注入，见 [Stable Diffusion 篇](/deep-learning/stable-diffusion/)（尤其是[第 6.5 节 Spatial cross-attention](/deep-learning/stable-diffusion/#65-spatial-cross-attention把文本注入特征图)和[第 7 节 SD 1.5 U-Net](/deep-learning/stable-diffusion/#7-精确的-sd-15-u-net逐模块实现)）以及 [Latent Diffusion 篇第 8 节](/deep-learning/latent-diffusion/#8-条件机制cross-attention-和拼接)。
- **反向传播与零初始化**：一层的权重梯度等于输出梯度乘以输入，见[神经网络基础第 2.3.1 节](/deep-learning/nn-basics/#231-计算图和链式法则)；把新增分支初始化为 0 让模型从恒等映射起步的通用思路，见[神经网络基础第 3.1.2 节](/deep-learning/nn-basics/#312-零初始化让新模块从什么都不做开始)和 [LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)。

## 1. 背景

Stable Diffusion 这类文生图模型已经能画出很像样的图，但“画得好”和“画得准”是两回事。这一章先说清楚问题出在哪里，再看两种最容易想到的办法为什么走不通，最后看 ControlNet 的思路巧在哪。后面各章的细节在这里只预告一句，并给出链接。

### 1.1 文字描述不了精确的空间结构

想让画面里的人“左手举过头顶、身体微微右倾”，或者让物体的轮廓、前后景的远近和手头的一张草图完全对上，文字几乎帮不上忙：再长的 prompt 也说不出每个像素该落在哪。这类信息本来就是图，最自然的给法是**再给模型一张和输出同样大小的图**（边缘图、深度图、人体骨架……），要求生成结果在每个位置上都照着它来。难点在于，这个模型原本只会读文字，现在要让它同时读懂一张图（详见[第 3.1 节](#31-文本管画什么条件图管怎么摆)）。

### 1.2 朴素做法为什么不够

最先想到的有两条路：

- **从头训一个带条件图的模型。** 代价和训练 Stable Diffusion 本身一样大，而且每换一种条件图就要重来一遍。
- **把条件图拼到输入上，微调整个模型。** 带条件的配对数据远少于训练原模型用的图文数据，微调一个庞大的网络容易[过拟合](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)，画质和对文本的理解都会变差；拼接还改了第一层的输入通道，新权重只能随机初始化，一开始就把原模型弄坏（数字和展开见[第 3.2 节](#32-为什么不直接微调整个模型)）。

这两条路的共同毛病是：想学新本事，就得拿已有的本事冒险。

### 1.3 冻结原模型，旁边加一条从 0 开始的支路

ControlNet 的思路是不去动原模型：原模型整个冻住，保留全部画图能力；另外复制它的一部分当作“控制支路”，专门学习怎么读条件图；支路的输出再通过**全零初始化**的卷积加回原模型。训练一开始，这条支路什么也不输出，模型和原来**完全一样**，训练只是从这个起点出发，一点点学会“按条件图修改特征”。下图是一个 block 上的样子，完整结构见[第 4 节](#4-结构和公式)，零卷积为什么在全零时还能学见[第 4.4 节](#44-全零的权重为什么还能学)。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 250" role="img" aria-label="ControlNet 的一个 block：冻结层、可训练拷贝和两个零卷积">
  <defs><marker id="bgc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <text x="40" y="58" class="lane">x</text>
  <path d="M55,52 L200,52" stroke="#667085" stroke-width="1.5" marker-end="url(#bgc)"/>
  <rect x="205" y="30" width="170" height="44" rx="6" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="290" y="50" text-anchor="middle">F：预训练的层</text>
  <text x="290" y="66" text-anchor="middle" class="sm">冻结</text>
  <path d="M377,52 L560,52" stroke="#667085" stroke-width="1.5" marker-end="url(#bgc)"/>
  <circle cx="575" cy="52" r="13" fill="#fff" stroke="#667085"/><text x="575" y="57" text-anchor="middle">+</text>
  <path d="M589,52 L690,52" stroke="#667085" stroke-width="1.5" marker-end="url(#bgc)"/>
  <text x="700" y="58" class="lane">y</text>
  <path d="M100,52 L100,170 L174,170" stroke="#667085" stroke-width="1.5" fill="none" marker-end="url(#bgc)"/>
  <text x="40" y="232" class="lane">c</text>
  <path d="M55,226 L80,226" stroke="#667085" stroke-width="1.5"/>
  <rect x="80" y="205" width="60" height="40" rx="6" fill="#fef3f2" stroke="#d92d20"/>
  <text x="110" y="230" text-anchor="middle" class="sm">零卷积</text>
  <path d="M140,225 L190,225 L190,186" stroke="#667085" stroke-width="1.5" fill="none" marker-end="url(#bgc)"/>
  <circle cx="190" cy="170" r="13" fill="#fff" stroke="#667085"/><text x="190" y="175" text-anchor="middle">+</text>
  <path d="M204,170 L230,170" stroke="#667085" stroke-width="1.5" marker-end="url(#bgc)"/>
  <rect x="235" y="148" width="170" height="44" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="320" y="168" text-anchor="middle">F 的拷贝</text>
  <text x="320" y="184" text-anchor="middle" class="sm">可训练，从 F 的权重出发</text>
  <path d="M407,170 L450,170" stroke="#667085" stroke-width="1.5" marker-end="url(#bgc)"/>
  <rect x="455" y="150" width="60" height="40" rx="6" fill="#fef3f2" stroke="#d92d20"/>
  <text x="485" y="175" text-anchor="middle" class="sm">零卷积</text>
  <path d="M515,170 L575,170 L575,67" stroke="#667085" stroke-width="1.5" fill="none" marker-end="url(#bgc)"/>
  <text x="590" y="130" class="sm">训练开始时这条支路输出 0：</text>
  <text x="590" y="146" class="sm">y 和原模型完全相同</text>
</svg>
<figcaption>一个 block 上的 ControlNet（[第 4.1 节](#41-一个-block-上的-controlnet)的简化版）。条件图 c 经过零卷积加到拷贝的输入上，拷贝的输出再经过零卷积加回原层的输出。两个零卷积的权重和偏置都初始化为 0。</figcaption>
</figure>

### 1.4 读完应该知道什么

读完全文，应该能回答：为什么冻结原模型再加一条支路，比直接微调更稳；零卷积为什么保证第 0 步等于原模型、又为什么能学起来（[第 4 节](#4-结构和公式)）；怎样在一个小模型上从头实现并训练它（[第 5 节](#5-最小实现tiny-controlnet)、[第 6 节](#6-实验在-fashionmnist-上训练一个-canny-controlnet)），SD 1.5 上的精确结构是什么样（[第 7 节](#7-sd-15-上的精确-controlnet)）；以及推理时 control scale、CFG 这些旋钮怎么用（[第 8 节](#8-推理control-scalecfg-与它们的组合)）。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape（SD 1.5，512×512） |
|---|---|---|---|
| $$z_t$$ | 带噪 latent（Tiny 版里是带噪图像 $$x_t$$） | `x_t` / `sample` | `[B, 4, 64, 64]` |
| $$t$$ | 时间步 | `t` | `[B]` |
| $$c_{\text{text}}$$ | 文本条件 | `encoder_hidden_states` | `[B, 77, 768]` |
| $$c_{\text{f}}$$ | 空间条件图（边缘、深度、姿态……） | `cond` / `controlnet_cond` | `[B, 3, 512, 512]`，范围 $$[0, 1]$$ |
| $$r_i$$ | 第 $$i$$ 条 skip 上的控制残差 | `down_residuals[i]` | 和第 $$i$$ 条 skip 同 shape |
| $$r_{\text{mid}}$$ | 中间层的控制残差 | `mid_residual` | `[B, 1280, 8, 8]` |
| $$s$$ | 控制强度 | `control_scale` / `controlnet_conditioning_scale` | 标量 |
| $$\mathcal F(\cdot;\Theta)$$、$$\Theta_c$$ | 一个冻结的模块及其参数；可训练拷贝的参数 | `base` 里的层、`control` 里的拷贝 | |
| $$\mathcal Z(\cdot;\Theta_{z1})$$、$$\mathcal Z(\cdot;\Theta_{z2})$$ | 输入端、输出端的零卷积 | `cond_zero`、`skip_zero` / `mid_zero` | |
| $$h_i$$、$$h_{\text{mid}}$$ | 冻结 U-Net 的第 $$i$$ 条 skip、中间层输出 | `skips[i]`、`x` | 和 $$r_i$$、$$r_{\text{mid}}$$ 同 shape |

第 4.1 节的 $$x$$、$$y$$、$$c$$ 是一个模块的输入特征、输出特征和（已编码的）条件，和 ControlNet 论文的写法一致；第 5 节代码里的 `c` 另指基础通道数。

## 3. ControlNet 要解决什么问题

### 3.1 文本管“画什么”，条件图管“怎么摆”

| 条件类型 | 控制的是 | 例子 |
|---|---|---|
| 类别、文本 | 内容和语义 | “a dog running on the beach” |
| 空间条件图 | 布局和几何 | 人在画面左边、举着右手；物体的轮廓；前后景的深度；每块区域属于什么类别 |

条件图和输出图**像素对齐**：条件图上 $$(i, j)$$ 处的信息，约束的就是输出图 $$(i, j)$$ 附近的内容。这种约束用文字几乎表达不了，而用卷积网络处理却很自然。

### 3.2 为什么不直接微调整个模型

最直接的想法是收集“条件图–图像”配对数据，把条件图拼到 U-Net 的输入上（例如 `torch.cat([z_t, cond], dim=1)`），再微调整个网络。问题在于：

- **数据量差距太大。** Stable Diffusion 是在几十亿张图文对上训练的，一个 Canny 或姿态数据集通常只有几万到几百万对。拿小数据微调整个 8.6 亿参数的 U-Net，很容易**过拟合**（见[神经网络基础第 3.3.1 节](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)）**、灾难性遗忘**，画质和对文本的理解一起变差。
- **改了输入层。** 拼接会改变第一层卷积的输入通道数，这一层的新权重只能随机初始化，训练一开始就破坏了原模型。
- **条件只在入口进入一次。** 要经过很多层才能影响到深层特征，信号可能被冲淡。

ControlNet 的目标是：**原模型的能力一点不丢，同时学会听条件图的话**。办法是把“保留能力”和“学习控制”分给两套参数。

### 3.3 什么冻结、什么训练

| 模块 | 状态 | 说明 |
|---|---|---|
| VAE、文本编码器 | 冻结 | 和 SD 训练时一样 |
| 原 U-Net（全部） | **冻结**，但仍然要前向 | 最终的噪声预测还是它输出的 |
| 可训练拷贝（编码器 + 中间层） | 训练 | 用原 U-Net 的权重初始化 |
| 条件编码器 | 训练 | 新建，把条件图变成特征 |
| 零卷积 | 训练 | 新建，初始化为 0 |

“冻结”只是优化器不更新这些参数，**前向计算一步都不少**，而且梯度还要从 loss 穿过冻结的解码器，传回控制残差（见 [5.3 节](#53-和冻结的-u-net-合起来)的易错点 2）。

## 4. 结构和公式

### 4.1 一个 block 上的 ControlNet

把网络里的一个模块（例如一组 ResBlock）记作 $$\mathcal{F}(\cdot;\Theta)$$，输入特征 $$x$$，输出 $$y = \mathcal{F}(x;\Theta)$$。ControlNet 对它做三件事：冻结 $$\Theta$$；复制一份参数 $$\Theta_c$$ 作为可训练拷贝；新增两个零卷积 $$\mathcal{Z}(\cdot;\Theta_{z1})$$、$$\mathcal{Z}(\cdot;\Theta_{z2})$$。输出变成 [[1]](#ref-1)：

<span id="eq-1"></span>

$$
y_c = \mathcal{F}(x;\Theta) + \mathcal{Z}\Big(\mathcal{F}\big(x + \mathcal{Z}(c;\Theta_{z1});\ \Theta_c\big);\ \Theta_{z2}\Big) \tag{1}
$$

- 第一项：冻结的原模块，原样保留；
- 括号里：可训练拷贝看到的是“原输入 + 经过零卷积的条件”；
- 第二项整体：拷贝的输出再经过一个零卷积，作为残差加回去。

初始化时 $$\Theta_{z1} = \Theta_{z2} = 0$$，于是 $$\mathcal{Z}(\cdot) = 0$$，$$y_c = y$$：**加上 ControlNet 之后，模型在第 0 步和原模型逐位相同**。

### 4.2 放到整个 U-Net 上

对 U-Net 来说，“模块”就是整个编码器加中间层。可训练拷贝在每个分辨率产生一个特征，各自过一个零卷积，加到冻结 U-Net **对应的 skip 连接**和**中间层输出**上：

<figure class="ddpm-fig">
<svg viewBox="0 0 760 420" role="img" aria-label="ControlNet 整体结构">
  <defs><marker id="ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
  <marker id="cr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#d92d20"/></marker></defs>
  <rect x="8" y="8" width="744" height="170" rx="10" fill="#eef4ff" stroke="#c7d7fe"/>
  <text x="20" y="30" class="lane">冻结的 U-Net（参数不更新）</text>
  <rect x="20" y="70" width="80" height="40" rx="7" fill="#fff" stroke="#475467"/><text x="60" y="94" text-anchor="middle">带噪 latent</text>
  <rect x="120" y="70" width="70" height="40" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="155" y="94" text-anchor="middle">conv_in</text>
  <rect x="210" y="70" width="90" height="40" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="255" y="94" text-anchor="middle">4 个 Down</text>
  <rect x="320" y="120" width="80" height="40" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="360" y="144" text-anchor="middle">Mid</text>
  <rect x="440" y="70" width="90" height="40" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="485" y="94" text-anchor="middle">4 个 Up</text>
  <rect x="560" y="70" width="80" height="40" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="600" y="94" text-anchor="middle">conv_out</text>
  <rect x="660" y="70" width="84" height="40" rx="7" fill="#ecfdf3" stroke="#12b76a"/><text x="702" y="94" text-anchor="middle">预测噪声</text>
  <line x1="100" y1="90" x2="118" y2="90" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="190" y1="90" x2="208" y2="90" stroke="#475467" marker-end="url(#ca)"/>
  <path d="M255,110 L255,140 L318,140" fill="none" stroke="#475467" marker-end="url(#ca)"/>
  <path d="M400,140 L485,140 L485,112" fill="none" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="530" y1="90" x2="558" y2="90" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="640" y1="90" x2="658" y2="90" stroke="#475467" marker-end="url(#ca)"/>
  <path d="M255,70 L255,50 L485,50 L485,68" fill="none" stroke="#475467" stroke-dasharray="5 4" marker-end="url(#ca)"/>
  <text x="370" y="35" text-anchor="middle" class="sm">12 条 skip（+ 控制残差）</text>
  <circle cx="370" cy="50" r="9" fill="#fff" stroke="#d92d20"/><text x="370" y="54" text-anchor="middle" style="fill:#d92d20">+</text>
  <circle cx="420" cy="140" r="9" fill="#fff" stroke="#d92d20"/><text x="420" y="144" text-anchor="middle" style="fill:#d92d20">+</text>
  <rect x="8" y="196" width="744" height="216" rx="10" fill="#fffbeb" stroke="#fde68a"/>
  <text x="20" y="218" class="lane">ControlNet（可训练）</text>
  <rect x="20" y="330" width="80" height="40" rx="7" fill="#fff" stroke="#475467"/><text x="60" y="354" text-anchor="middle">条件图</text>
  <rect x="120" y="330" width="90" height="40" rx="7" fill="#fff" stroke="#f79009"/><text x="165" y="348" text-anchor="middle">条件编码器</text><text x="165" y="363" text-anchor="middle" class="sm">末层零卷积</text>
  <rect x="120" y="260" width="70" height="40" rx="7" fill="#fff" stroke="#f79009"/><text x="155" y="279" text-anchor="middle">conv_in</text><text x="155" y="293" text-anchor="middle" class="sm">拷贝</text>
  <circle cx="232" cy="280" r="9" fill="#fff" stroke="#475467"/><text x="232" y="284" text-anchor="middle">+</text>
  <rect x="255" y="260" width="90" height="40" rx="7" fill="#fff" stroke="#f79009"/><text x="300" y="279" text-anchor="middle">4 个 Down</text><text x="300" y="293" text-anchor="middle" class="sm">拷贝</text>
  <rect x="370" y="260" width="80" height="40" rx="7" fill="#fff" stroke="#f79009"/><text x="410" y="279" text-anchor="middle">Mid</text><text x="410" y="293" text-anchor="middle" class="sm">拷贝</text>
  <rect x="300" y="215" width="140" height="30" rx="7" fill="#fef3f2" stroke="#d92d20"/><text x="370" y="235" text-anchor="middle">13 个零卷积</text>
  <path d="M60,110 L60,240 L155,240 L155,258" fill="none" stroke="#475467" stroke-dasharray="5 4" marker-end="url(#ca)"/>
  <text x="66" y="234" class="sm">同一个 latent</text>
  <line x1="190" y1="280" x2="221" y2="280" stroke="#475467" marker-end="url(#ca)"/>
  <path d="M210,350 L232,350 L232,291" fill="none" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="100" y1="350" x2="118" y2="350" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="241" y1="280" x2="253" y2="280" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="345" y1="280" x2="368" y2="280" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="300" y1="260" x2="320" y2="247" stroke="#475467" marker-end="url(#ca)"/>
  <line x1="410" y1="260" x2="400" y2="247" stroke="#475467" marker-end="url(#ca)"/>
  <path d="M340,215 L340,62 L362,55" fill="none" stroke="#d92d20" stroke-width="1.6" marker-end="url(#cr)"/>
  <path d="M420,215 L420,151" fill="none" stroke="#d92d20" stroke-width="1.6" marker-end="url(#cr)"/>
  <text x="470" y="290" class="sm">时间步、文本条件两边都输入</text>
  <text x="470" y="308" class="sm">拷贝的输出只当残差用，不经过解码器</text>
  <text x="470" y="384" class="sm">红线：控制残差 × control scale</text>
</svg>
<figcaption>ControlNet 的整体数据流。上面的 U-Net 全部冻结；下面的拷贝只有编码器和中间层，没有解码器。红色是经过零卷积的残差，加到 skip 和中间层输出上。</figcaption>
</figure>

写成公式：设冻结 U-Net 的第 $$i$$ 条 skip 是 $$h_i$$、中间层输出是 $$h_{\text{mid}}$$，ControlNet 输出残差 $$r_1, \dots, r_{12}, r_{\text{mid}}$$，则解码器看到的是

<span id="eq-2"></span>

$$
\begin{aligned}
\tilde h_i &= h_i + s \cdot r_i \quad (i = 1, \dots, 12), \\
\tilde h_{\text{mid}} &= h_{\text{mid}} + s \cdot r_{\text{mid}}
\end{aligned} \tag{2}
$$

其他一切照旧：训练目标还是预测噪声的 MSE，采样器还是 DDPM（见[扩散模型原理篇的整体结构](/deep-learning/diffusion-study/#11-扩散模型在做什么)）/ DDIM（见[DDIM 篇第 3 节](/deep-learning/ddim/#3-构造能跳步的反向过程)）/ DPM-Solver，**ControlNet 只改变“噪声预测网络”这个黑盒内部的计算**。

<span id="eq-3"></span>

$$
\mathcal{L} = \mathbb{E}_{z_0,\,t,\,c_{\text{text}},\,c_{\text{f}},\,\epsilon}\Big[\big\lVert \epsilon - \epsilon_\theta(z_t,\ t,\ c_{\text{text}},\ c_{\text{f}})\big\rVert_2^2\Big] \tag{3}
$$

> **易错点**
>
> 1. **残差加在 skip 和中间层上，不加在编码器的主路径上。** 冻结 U-Net 的编码器照常计算，控制残差只影响“传给解码器的东西”。加到编码器主路径上会改变后面所有层的输入，这已经不是 ControlNet 的结构了。
> 2. **拷贝不需要解码器。** ControlNet 的任务是产生修正量，最终输出仍由冻结的解码器负责。所以拷贝只是“半个 U-Net”，参数量约为原 U-Net 的 42%（[第 7 节](#7-sd-15-上的精确-controlnet)）。
> 3. **条件图只有一张，但 ControlNet 每一步都要重新算。** 残差依赖当前的 $$z_t$$ 和 $$t$$，不能只算一次缓存起来，每个去噪步都要多算一次“半个 U-Net”。论文报告的是训练时的开销：和直接训练 SD 相比，每次迭代多用约 23% 的显存、约 34% 的时间 [[1]](#ref-1)。

### 4.3 为什么要零初始化

如果最后一层用普通的随机初始化，训练第 0 步拷贝就会输出随机残差，加到 13 个位置上 [[1]](#ref-1)：

$$
\tilde h_i = h_i + \underbrace{\text{随机噪声}}_{\text{立刻破坏原模型}}
$$

原模型的输出被打乱，训练的前一段时间要先花在“把这些随机扰动消掉”上，而且大梯度会一路传回拷贝，把从原模型继承来的好权重也搅乱。零初始化保证起点就是原模型，训练只在它的基础上一点点加控制。[6.2 节](#62-零初始化-vs-随机初始化)的实验会直接对比两种初始化。

零初始化不是数学上的必需品：任何“新增路径初始输出为 0”的设计都能达到同样目的（见[神经网络基础第 3.1.2 节](/deep-learning/nn-basics/#312-零初始化让新模块从什么都不做开始)），例如零初始化的标量门控、LoRA（见[LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)）里把 $$B$$ 矩阵初始化为 0。关键是那个性质，不是卷积本身。

### 4.4 全零的权重为什么还能学

一个自然的疑问是：权重全为 0 时，梯度是否也为 0，导致参数无法更新？看一个 1×1 卷积（就是逐位置的线性层）$$y = W x + b$$，链式法则（见[神经网络基础第 2.3.1 节](/deep-learning/nn-basics/#231-计算图和链式法则)）给出

<span id="eq-4"></span>

$$
\begin{aligned}
\frac{\partial \mathcal{L}}{\partial W} &= \frac{\partial \mathcal{L}}{\partial y}\, x^\top, \\
\frac{\partial \mathcal{L}}{\partial b} &= \frac{\partial \mathcal{L}}{\partial y}, \\
\frac{\partial \mathcal{L}}{\partial x} &= W^\top \frac{\partial \mathcal{L}}{\partial y}
\end{aligned} \tag{4}
$$

- $$\partial\mathcal{L}/\partial W$$ 只取决于输入 $$x$$ 和上游梯度，和 $$W$$ 本身无关。$$x$$ 是拷贝输出的特征，不为 0，所以**零卷积在第一步就有梯度**，一步之后就不再是 0。
- 但 $$\partial\mathcal{L}/\partial x = W^\top(\cdot)$$ 在 $$W = 0$$ 时恰好是 0：**第一步时，零卷积前面的所有参数（拷贝、条件编码器、输入端的零卷积）都拿不到梯度**。

同样的道理一层层往前推，训练的真实顺序是：

1. 第 1 步只有输出端的零卷积在动；
2. 它们变成非零之后，第 2 步梯度流进拷贝；输入端零卷积的输入是条件特征（不为 0），所以它也在第 2 步开始动；
3. 条件编码器在输入端零卷积**前面**，要等输入端零卷积变成非零，第 3 步才拿到梯度。

<details class="callout" markdown="1">
<summary markdown="span">推导：Zero Convolution 的前向恒等性与三步破冰（为什么不会死锁）</summary>

把[式 (1)](#eq-1)里的单块 ControlNet 拆成四步中间变量（1×1 卷积在每个空间位置上是独立的线性变换，多位置只需对空间维度求和，这里写出单位置形式）：

$$
\begin{aligned}
z_1 &= \mathcal{Z}(c;\Theta_{z1}) = W_1 c + b_1, \\
u &= x + z_1, \\
h &= \mathcal{F}(u;\Theta_c), \\
y_c &= \mathcal{F}(x;\Theta) + \mathcal{Z}(h;\Theta_{z2}) = \mathcal{F}(x;\Theta) + W_2 h + b_2.
\end{aligned}
$$

**1. 第 0 步前向严格等于原预训练分支。** 初始时 $$W_1 = 0,\, b_1 = 0,\, W_2 = 0,\, b_2 = 0$$，且 $$\Theta_c^{(0)} = \Theta$$。逐式代入：

$$
\begin{aligned}
z_1^{(0)} &= 0, \qquad u^{(0)} = x, \qquad h^{(0)} = \mathcal{F}(x;\Theta_c^{(0)}) = \mathcal{F}(x;\Theta), \\
y_c^{(0)} &= \mathcal{F}(x;\Theta) + 0 \cdot h^{(0)} + 0 = \mathcal{F}(x;\Theta).
\end{aligned}
$$

这不仅保证网络输出与原模型逐位相同，还保证拷贝接收到的输入 $$u^{(0)} = x$$ 是干净的预训练分布，因而输出特征 $$h^{(0)}$$ **非零且各通道互不相同**。

**2. 第 0 步反向：输入梯度为 0，但权重梯度非零。** 记上游传到 $$y_c$$ 的梯度为 $$g = \partial\mathcal{L}/\partial y_c$$（去噪训练中预测噪声与真实噪声有误差，一般 $$g \neq 0$$）。对输出端零卷积套用[式 (4)](#eq-4)：

$$
\begin{aligned}
\frac{\partial \mathcal{L}}{\partial W_2}\Big\rvert_{t=0} &= g\,(h^{(0)})^\top \neq 0, \qquad
\frac{\partial \mathcal{L}}{\partial b_2}\Big\rvert_{t=0} = g \neq 0, \\
\frac{\partial \mathcal{L}}{\partial h}\Big\rvert_{t=0} &= (W_2^{(0)})^\top g = 0.
\end{aligned}
$$

虽然回传给拷贝的梯度 $$\partial\mathcal{L}/\partial h = 0$$，但 $$\partial\mathcal{L}/\partial W_2$$ **不乘 $$W_2$$**，只取决于非零的 $$g$$ 和非零的特征 $$h^{(0)}$$。于是第 1 次优化器更新（以步长 $$\eta$$ 的 SGD 为例）立刻把输出零卷积推离 0：

$$
\begin{aligned}
W_2^{(1)} &= W_2^{(0)} - \eta\, g\,(h^{(0)})^\top = -\eta\, g\,(h^{(0)})^\top \neq 0, \\
b_2^{(1)} &= -\eta\, g \neq 0.
\end{aligned}
$$

**3. 为什么不会像“全零初始化 MLP”那样对称死锁？** 普通多层网络若所有层全零初始化，隐藏层输出 $$h = 0$$，导致每一层权重梯度 $$g h^\top = 0$$，彻底学不动。这里零卷积吃的是**预训练拷贝**产出的非零特征 $$h^{(0)}$$，各通道数值互异，所以 $$W_2^{(1)}$$ 在第 1 步就打破了对称。

**4. 第 2、3 步接力启动。** 一旦 $$W_2^{(1)} \neq 0$$，第 2 步反向时 $$\partial\mathcal{L}/\partial h = (W_2^{(1)})^\top g \neq 0$$，梯度顺利进入拷贝 $$\Theta_c$$，并沿残差加法 $$u = x + z_1$$ 传到输入端零卷积：$$\partial\mathcal{L}/\partial W_1 = (\partial\mathcal{L}/\partial u)\,c^\top \neq 0$$，更新后 $$W_1^{(2)} \neq 0$$；第 3 步梯度再穿过 $$W_1^{(2)}$$，条件编码器开始学习。这与 [LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)中 $$B = 0$$、$$A \neq 0$$ 的两步启动是同一原理。

</details>

[5.4 节](#54-训练一步)的代码检查了第 1 步，[第 5 节开头的最小版本](#5-最小实现tiny-controlnet)能看到第 2 步。

> **易错点**
>
> 1. **零初始化要同时清零 weight 和 bias。** 只清零 weight，bias 的默认初始化会让输出变成一个非零常数，第 0 步就不再等于原模型。
> 2. **“零卷积学得慢”是个误解。** 它在第一步就更新；论文里拷贝的学习速度和普通微调相当。真正慢的是“学会听条件图”这件事本身，见 [6.1 节](#61-突然收敛)的“突然收敛”。

#### 手算一遍

零卷积就是一个权重 $$W$$、偏置 $$b$$ 都为 0 的 $$1 \times 1$$ 卷积。它的输出 $$y = W x + b$$ 起初恒为 0，但它的梯度不是 0：

$$
\frac{\partial \mathcal L}{\partial W} = \frac{\partial \mathcal L}{\partial y}\, x^\top
$$

只和输入 $$x$$、输出梯度有关，和 $$W$$ 本身无关。设某个通道的输入 $$x = (1, 2)$$，输出梯度是 $$0.5$$，学习率 $$0.1$$：一步 SGD 后 $$W = -0.1 \times 0.5 \times (1, 2) = (-0.05, -0.1)$$，已经不是 0 了。之后这条支路就开始影响输出。

反过来，零卷积**前面**的层（拷贝）在第一步拿不到梯度：梯度要穿过 $$W$$ 才能往回传，而 $$W = 0$$。所以训练的头几步里，各部分是依次“启动”的（见上文）。

## 5. 最小实现：Tiny ControlNet

这一节在 [DDPM 篇第 6.4 节](/deep-learning/ddpm-from-scratch/#64-tiny-u-net)的 Tiny U-Net 上加 ControlNet。Tiny U-Net 只有一层下采样，于是 skip 只有一条、中间层一个，ControlNet 只需要输出两个残差。结构和 SD 上的完全一样，只是规模小到可以在 CPU 上训练。

#### 最小版本

用线性层代替卷积，搭一个最小的“冻结层 + 拷贝 + 两个零层”，验证第 0 步输出和原层逐位相同，以及零层在更新后开始变化：

```python
import copy
import torch
import torch.nn as nn

torch.manual_seed(0)
block = nn.Sequential(nn.Linear(8, 8), nn.ReLU())        # 预训练好的一层（冻结）
copy_ = copy.deepcopy(block)                             # 先复制，再冻结原层：拷贝是可训练的
block.requires_grad_(False)
zero_in, zero_out = nn.Linear(8, 8), nn.Linear(8, 8)     # 两个“零卷积”（这里用线性层代替）
for z in (zero_in, zero_out):
    nn.init.zeros_(z.weight)
    nn.init.zeros_(z.bias)

def controlled(x, c):
    return block(x) + zero_out(copy_(x + zero_in(c)))    # y = F(x) + Z(F_copy(x + Z(c)))

x, c, target = torch.randn(16, 8), torch.randn(16, 8), torch.randn(16, 8)
print(torch.equal(controlled(x, c), block(x)))           # True：第 0 步和原模型逐位相同

params = list(copy_.parameters()) + list(zero_in.parameters()) + list(zero_out.parameters())
opt = torch.optim.SGD(params, lr=0.1)
for step in range(2):
    loss = ((controlled(x, c) - target) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    w_out, w_in = zero_out.weight.abs().sum().item(), zero_in.weight.abs().sum().item()
    print(step, round(w_out, 4), round(w_in, 4))
# 第一次更新后 zero_out 已经不是 0；zero_in 要等 zero_out 不为 0 之后（第二次更新）才开始变化
```

回顾 Tiny U-Net 的前向（`c` 是基础通道数）：

```text
x_t [B,C,H,W] → encoder → skip [B,c,H,W] → down → bottleneck → h [B,2c,H/2,W/2]
              → up → 和 skip 拼接 [B,2c,H,W] → decoder → output → ε̂ [B,C,H,W]
```

### 5.1 零卷积

```python
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_zero_conv(in_channels, out_channels=None, kernel_size=1):
    """weight 和 bias 都为 0 的卷积：[B, C_in, H, W] → [B, C_out, H, W]，初始输出恒为 0"""
    layer = nn.Conv2d(in_channels, out_channels or in_channels, kernel_size,
                      padding=kernel_size // 2)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer
```

### 5.2 控制分支

<figure class="sd-img">
<a href="/deep-learning/assets/controlnet/tiny_control_branch.png"><img src="/deep-learning/assets/controlnet/tiny_control_branch.png" alt="Tiny ControlNet 控制分支流程图"></a>
<figcaption>控制分支：条件图经过条件编码器和零卷积，加到 x_t 上，再走一遍复制来的 encoder、下采样和 bottleneck；两个输出各过一个零卷积，就是要加回 U-Net 的两个残差。图中 time_cond 来自共享的时间编码；下面的代码给拷贝复制了一份自己的时间 MLP，和 SD 上的 ControlNet 一致。</figcaption>
</figure>

对应 [4.1 节](#41-一个-block-上的-controlnet)的公式：$$\mathcal{Z}(c;\Theta_{z1})$$ 是 `cond_zero(cond_encoder(cond))`，$$\mathcal{F}(\cdot;\Theta_c)$$ 是复制来的 `encoder → down → bottleneck`，$$\mathcal{Z}(\cdot;\Theta_{z2})$$ 是 `skip_zero`、`mid_zero`。

```python
class TinyControlBranch(nn.Module):
    def __init__(self, base_unet, condition_channels=1, hint_channels=16):
        super().__init__()
        c = base_unet.encoder.conv1.out_channels        # 基础通道数
        in_ch = base_unet.encoder.conv1.in_channels     # x_t 的通道数
        self.time_dim = base_unet.time_dim
        # Θ_c：复制原 U-Net 的前半段（数值相同、参数独立）
        self.time_mlp = copy.deepcopy(base_unet.time_mlp)
        self.encoder = copy.deepcopy(base_unet.encoder)
        self.down = copy.deepcopy(base_unet.down)
        self.bottleneck = copy.deepcopy(base_unet.bottleneck)
        # 条件编码器：普通卷积，正常初始化
        self.cond_encoder = nn.Sequential(
            nn.Conv2d(condition_channels, hint_channels, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hint_channels, hint_channels, 3, padding=1), nn.SiLU(),
        )
        self.cond_zero = make_zero_conv(hint_channels, in_ch)     # Θ_z1：条件 → x_t 的通道数
        self.skip_zero = make_zero_conv(c)                        # Θ_z2：两个输出各一个
        self.mid_zero = make_zero_conv(2 * c)

    def forward(self, x_t, t, cond):                 # cond: [B, C_cond, H, W]，和 x_t 同分辨率
        time_emb = self.time_mlp(sinusoidal_timestep_embedding(t, self.time_dim))
        h = x_t + self.cond_zero(self.cond_encoder(cond))         # x + Z(c)
        skip = self.encoder(h, time_emb)                          # [B, c, H, W]
        mid = self.bottleneck(self.down(skip), time_emb)          # [B, 2c, H/2, W/2]
        return self.skip_zero(skip), self.mid_zero(mid)           # 两个残差，初始都是 0
```

### 5.3 和冻结的 U-Net 合起来

<figure class="sd-img">
<a href="/deep-learning/assets/controlnet/tiny_controlnet_framework.png"><img src="/deep-learning/assets/controlnet/tiny_controlnet_framework.png" alt="Tiny ControlNet 整体流程图"></a>
<figcaption>Tiny ControlNet 的完整数据流。橙色是输入，绿色是输出，紫色是模块和运算，蓝色是中间 tensor。上半部分是冻结的 U-Net，下半部分是可训练的控制分支：ctrl_zero_skip 乘 ctrl_scale 后加到 skip 上（在下采样之前取出的那份特征），再和上采样结果拼接送进 decoder；ctrl_zero_mid 加到 bottleneck 的输出上。</figcaption>
</figure>

外层模型把 U-Net 的前向拆开，在两个位置各插一次加法：

```python
class TinyControlNet(nn.Module):
    def __init__(self, base_unet, condition_channels=1):
        super().__init__()
        # 顺序很重要：先复制，再冻结（见易错点 1）
        self.control = TinyControlBranch(base_unet, condition_channels)
        self.base = base_unet.requires_grad_(False).eval()

    def train(self, mode=True):                      # 训练模式只作用于控制分支
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, x_t, t, cond, control_scale=1.0):
        r_skip, r_mid = self.control(x_t, t, cond)                   # 可训练分支：两个残差
        b = self.base
        time_emb = b.time_mlp(sinusoidal_timestep_embedding(t, b.time_dim))
        skip = b.encoder(x_t, time_emb)                        # [B, c, H, W]
        h = b.attention(b.bottleneck(b.down(skip), time_emb))  # [B, 2c, H/2, W/2]
        h = h + control_scale * r_mid                          # h̃_mid = h_mid + s·r_mid
        skip = skip + control_scale * r_skip                   # h̃_skip = h_skip + s·r_skip
        h = torch.cat([b.up(h), skip], dim=1)
        return b.output(b.decoder(h, time_emb))                      # ε̂，[B, C, H, W]
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 2–6 行（先复制、再冻结）**：先实例化 `TinyControlBranch(base_unet, ...)`，内部用 `copy.deepcopy` 拷贝前半段权重；再对 `base_unet` 调 `requires_grad_(False).eval()`。若顺序颠倒，`deepcopy` 会把 `requires_grad=False` 一并带进控制分支，导致拷贝完全不更新。
- **第 8–11 行（重写 `train()`）**：PyTorch 的 `model.train()` 会递归把所有子模块切到训练模式。这里在 `super().train(mode)` 后强制 `self.base.eval()`，确保冻结主干里的 Dropout / BatchNorm 统计量不被训练模式扰动。
- **第 14 行**：调用可训练分支，得到两条初始全为 0 的控制残差 `r_skip`（`[B, c, H, W]`）和 `r_mid`（`[B, 2c, H/2, W/2]`）。
- **第 15–18 行**：手动展开冻结主干 `self.base` 的编码器与中间层前向。注意这里**不能**包进 `torch.no_grad()`，否则后续经过 `decoder` 的计算图会断开，梯度无法回传到 `r_skip` 与 `r_mid`。
- **第 19–20 行**：对应[式 (2)](#eq-2)，把两条残差乘上 `control_scale` 加到中间层输出 `h` 和跳连特征 `skip` 上，且不修改编码器主路径。
- **第 21–22 行**：将上采样特征与注入残差后的 `skip` 沿通道维拼接，送入冻结的 `decoder` 与 `output` 得到最终噪声预测 $$\hat\epsilon$$。

</details>

> **易错点**
>
> 1. **先 `deepcopy` 再冻结。** `copy.deepcopy` 会把 `requires_grad` 一起复制。如果先对 base 调 `requires_grad_(False)`，再复制，拷贝出来的 encoder、down、bottleneck 也全是冻结的，真正在训练的只剩条件编码器和零卷积，ControlNet 退化成一个很弱的适配器。**这个错误不会报错**，loss 也会下降，只是控制效果差很多。建好之后用 `sum(p.numel() for p in model.parameters() if p.requires_grad)` 核对一下可训练参数量。
> 2. **冻结 ≠ `torch.no_grad()`。** 冻结 U-Net 的前向不能整体包在 `no_grad` 里：残差 $$r$$ 要经过冻结的 decoder 才影响 loss，梯度必须从 loss 穿过 decoder 传回 $$r$$。只有和残差无关的计算（VAE 编码、文本编码）可以放进 `no_grad`。
> 3. **`model.train()` 会把冻结的 base 也切到训练模式。** 如果 base 里有 Dropout 或 BatchNorm（见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)与[第 3.3.5 节](/deep-learning/nn-basics/#335-train--eval-模式)），冻结的模型在训练时就会表现得和原模型不一样。重写 `train()`，让 base 始终 `eval()`。
> 4. **拷贝要有自己的时间 MLP。** 手绘图里两边共用一个冻结的时间编码，也能工作；但 SD 上的 ControlNet 复制的是整个前半段，包括时间嵌入层，拷贝可以学自己的时间响应。

### 5.4 训练一步

训练和 DDPM 完全一样，只是多传一个条件图，优化器里只放可训练参数：

```python
def controlnet_training_step(model, optimizer, x0, cond, sched):
    model.train()                                                  # base 仍是 eval（见上）
    t = torch.randint(0, sched["betas"].shape[0], (x0.shape[0],), device=x0.device)   # [B]
    noise = torch.randn_like(x0)                                   # ε
    a = sched["sqrt_alpha_bars"][t].view(-1, 1, 1, 1)
    s = sched["sqrt_one_minus_alpha_bars"][t].view(-1, 1, 1, 1)
    x_t = a * x0 + s * noise                                       # x_t = √ᾱ x0 + √(1−ᾱ) ε
    loss = F.mse_loss(model(x_t, t, cond), noise)                  # ‖ε − ε_θ(x_t, t, c)‖²
    optimizer.zero_grad(set_to_none=True)
    loss.backward()                              # 梯度穿过冻结的 decoder 回到残差
    optimizer.step()
    return loss.item()


# 只把可训练参数交给优化器
# optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
```

用一个随机初始化的 Tiny U-Net 就能验证 [4.3 节](#43-为什么要零初始化)、[4.4 节](#44-全零的权重为什么还能学)的几个结论：

```python
torch.manual_seed(0)
base = TinyUNet(in_channels=1, base_channels=32, time_dim=128).eval()
model = TinyControlNet(base)
x_t, t = torch.randn(4, 1, 28, 28), torch.randint(0, 300, (4,))
cond = (torch.rand(4, 1, 28, 28) > 0.8).float()

# 1. 第 0 步：加了 ControlNet 的输出和原模型逐位相同
with torch.no_grad():
    assert torch.equal(model(x_t, t, cond), base(x_t, t))

# 2. 先复制后冻结：可训练的只有控制分支，base 一个都没有
assert all(not p.requires_grad for p in model.base.parameters())
assert all(p.requires_grad for p in model.control.parameters())

# 3. 第一次反向：只有输出端的零卷积有梯度，它前面的参数梯度都是 0
F.mse_loss(model(x_t, t, cond), torch.randn_like(x_t)).backward()
grad = {n: p.grad.abs().sum().item() for n, p in model.control.named_parameters()}
assert grad["skip_zero.weight"] > 0 and grad["mid_zero.weight"] > 0
assert grad["encoder.conv1.weight"] == 0 and grad["cond_zero.weight"] == 0
```

### 5.5 采样

采样器一行不用改，只要把“噪声预测网络”换成带条件图的版本。条件图在整条反向链里保持不变：

```python
@torch.no_grad()
def sample_controlnet_ddim(model, cond, sched, num_steps=50, control_scale=1.0):
    model.eval()
    steps = ddim_timesteps(sched["betas"].shape[0], num_steps)      # DDIM 篇 6 节
    x = torch.randn(cond.shape[0], 1, *cond.shape[-2:])             # x_T ~ N(0, I)
    for i, t_index in enumerate(steps):
        prev = steps[i + 1] if i + 1 < len(steps) else -1
        t = torch.full((x.shape[0],), t_index, dtype=torch.long)
        eps = model(x, t, cond, control_scale)      # 唯一的变化：多了 cond 和 scale
        abar_t = sched["alpha_bars"][t_index]
        abar_s = sched["alpha_bars"][prev] if prev >= 0 else abar_t.new_tensor(1.0)
        x0_hat = (x - (1 - abar_t).sqrt() * eps) / abar_t.sqrt()    # x̂0
        x = abar_s.sqrt() * x0_hat + (1 - abar_s).sqrt() * eps      # η = 0 的 DDIM 一步
    return x
```

## 6. 实验：在 FashionMNIST 上训练一个 Canny ControlNet

拿 DDPM 篇里训练好的类别条件 Tiny U-Net（FashionMNIST，$$T = 300$$，基础通道 48，46 万参数）做冻结的 base，用 OpenCV 的 Canny（阈值 50/150）从每张训练图提取边缘图作为条件，训练 [5.2 节](#52-控制分支)的控制分支（33 万可训练参数，包括复制的类别嵌入）：

- batch 64，AdamW（见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)），学习率 $$10^{-4}$$，3000 步（CPU 上约 12 分钟）；
- 和论文一样，训练时以 50% 的概率**丢掉文本条件**，这里换成丢掉类别标签（用 ∅ 代替），逼着 ControlNet 只看边缘图也能认出是什么东西；
- 评估：取测试集前 64 张图的边缘图作条件，不给类别，DDIM 20 步生成，再对生成图提取 Canny 边缘，和条件边缘图算 F1（允许 1 像素误差）。

作为参照，真实图片和它自己的边缘图 F1 = 1.0；而**完全不受控**的生成图拿去和随便一张别的边缘图比，F1 也有约 0.64（衣服大致都在画面中间，边缘总会碰巧对上一部分）。所以下面要看的是 F1 **比 0.64 高出多少**，而不是它的绝对值。

### 6.1 突然收敛

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/controlnet/samples_over_steps.png" alt="训练过程中同一组边缘图、同一组初始噪声的生成结果">
  <figcaption>第一行是条件边缘图，最后一行是原图；中间每行是训练到第 N 步时、用同一个 $$x_T$$、不给类别生成的结果。</figcaption>
</figure>

几个现象 [[1]](#ref-1)：

- **第 0 步和第 200 步几乎一模一样**，都等于冻结 base 的无条件生成。这正是零卷积的效果：训练开始时 ControlNet 对输出没有任何影响，base 的生成能力原样保留，不会因为加了一个新分支就先被“打坏”。
- **约 300 步开始突然学会**：在 64 张评估图上算的 F1（[6.2 节](#62-零初始化-vs-随机初始化)的曲线）前 250 步一直停在 0.62 左右，300 步开始上升，600 步已经到 0.79；上图的 8 个样本在 400 到 600 步之间陆续对上轮廓，鞋、长裤最先。论文里把这叫 *sudden convergence*（SD 上一般在 1 万步以内出现，前面几千步看起来“什么都没学会”，然后某一步突然开始听条件图）。原因是零卷积的权重要先从 0 长到一定大小，残差才开始实质影响输出；在那之前 loss 几乎不动。
- 3000 步后轮廓基本都对上了，但纹理（“Lee” 字样、格子衬衫）没有出现：边缘图只给了“在哪里有边”，Tiny base 本身也画不出这么细的纹理。

### 6.2 零初始化 vs 随机初始化

把两个输出零卷积 `skip_zero`、`mid_zero` 换成普通随机初始化（`cond_zero` 仍是零），其余完全不变，再训 1500 步：

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/controlnet/f1_curve.png" alt="零初始化与随机初始化的边缘 F1 随训练步数变化">
  <figcaption>边缘 F1 随训练步数的变化。虚线：不受控时的水平（生成图和不匹配的边缘图比较）。</figcaption>
</figure>

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/controlnet/step0_zero_vs_random.png" alt="第 0 步时零初始化与随机初始化的生成结果">
  <figcaption>第 0 步（还没训练）的生成结果：零初始化完全等于 base；随机初始化已经被一些随机残差扰动了。</figcaption>
</figure>

- 零初始化在约 300 步开始起飞，随机初始化要到约 750 步之后，**晚了一倍多**；1500 步时零初始化 0.84，随机初始化 0.83，后期差不多能追上。
- 在这么小的模型上，随机初始化的初始扰动不大，图没有被完全打坏，所以差距主要体现在“起飞时间”上。在 SD 这种大模型上，13 路随机残差同时注入 U-Net 的每一层 skip，初始输出会直接变成噪声或色块，前期的梯度主要花在“把残差压回去”上，这正是论文选择零卷积的原因。
- 注意这只是单个随机种子、CPU 上的小实验，具体步数会随种子浮动，这里只说明趋势。

### 6.3 control scale

推理时把残差乘一个系数 $$s$$（[8.1 节](#81-control-scale-和-cfg-是两个独立的旋钮)），用训练好的 3000 步模型、同一组 $$x_T$$ 扫 $$s$$：

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/controlnet/control_scale_sweep.png" alt="不同 control scale 下的生成结果">
  <figcaption>同一组边缘图、同一个 $$x_T$$，只改 control scale。</figcaption>
</figure>

| control scale | 0 | 0.25 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| 边缘 F1（8 张） | 0.68 | 0.72 | 0.78 | 0.88 | 0.94 | 0.97 |

- $$s = 0$$ 精确退化回 base（第一行和 [6.1 节](#61-突然收敛)图里的第 0 步一致），$$s$$ 越大越贴边缘图。这张表只用了评估集的前 8 张图，所以 $$s = 0$$ 的 0.68 和 F1 曲线里第 0 步的 0.62（64 张）不一样：两者都是 base 本身的输出，差别只来自样本数。
- $$s > 1$$ 是训练时没见过的设定：这里边缘更贴了，但亮度和质感开始变“硬”（裤子变细、颜色变暗）。在 SD 上，scale 过大常见的表现是过饱和、纹理发脆，所以实践里一般在 0.5 到 1.2 之间调。

> **易错点（实验）**
> 1. **F1 别看绝对值。** 不受控时 F1 就有约 0.64，要和“不匹配边缘图”这个基线比；不做这个对比，很容易以为第 0 步就已经“有 60% 的控制效果”。
> 2. **前几百步 loss 和样本都不动，不代表代码错了。** 这是零卷积 + 突然收敛的正常表现；判断代码对不对，用 [5.4 节](#54-训练一步)的检查（初始输出等于 base、第一步梯度只落在输出零卷积上）。
> 3. **评估时要固定 $$x_T$$ 和条件图。** 不然不同步数之间的差异会被采样噪声淹没。
> 4. **类别丢弃不能省。** 训练时一直给类别的话，ControlNet 会偷懒依赖类别信息，推理时不给类别就控不住；这对应论文里 50% 置空 prompt 的做法（[9.2 节](#92-训练一步)）。

## 7. SD 1.5 上的精确 ControlNet

Tiny 版和 SD 1.5 版只有三处不同：U-Net 是 latent 空间里 4 层的大 U-Net；条件图比 latent 大 8 倍，需要一个会下采样的条件编码器；残差不是 2 个，而是 12 + 1 个。下面的代码直接复用 [Stable Diffusion 篇第 7 节](/deep-learning/stable-diffusion/#7-精确的-sd-15-u-net逐模块实现)的 `SD15UNet` 和它的各个 block。 [[2]](#ref-2)

### 7.1 条件编码器：把 512×512 的条件图降到 64×64

条件图是像素空间的 `[B, 3, 512, 512]`，而 U-Net 在 `[B, 4, 64, 64]` 的 latent 上工作。ControlNet 用一个很小的卷积网络把条件图降 8 倍，输出 320 通道，加到拷贝的 `conv_in` 输出上（对应 [4.1 节](#41-一个-block-上的-controlnet)公式里的 $$x + \mathcal{Z}(c)$$）。注意它**不经过 VAE**（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）：条件图直接在像素空间被这个小网络编码。

```text
cond [B,3,512,512] → conv 3→16 → (conv 16→16, conv 16→32 stride 2) → [B,32,256,256]
                   → (conv 32→32, conv 32→96 stride 2) → [B,96,128,128]
                   → (conv 96→96, conv 96→256 stride 2) → [B,256,64,64]
                   → 零卷积 3×3 256→320 → [B,320,64,64]
```

```python
class ControlNetConditioningEmbedding(nn.Module):
    """条件图 [B, 3, 8h, 8w] → [B, 320, h, w]：3 次 stride 2 把分辨率降到 latent 大小"""
    def __init__(self, cond_channels=3, block_channels=(16, 32, 96, 256), out_channels=320):
        super().__init__()
        self.conv_in = nn.Conv2d(cond_channels, block_channels[0], 3, padding=1)
        blocks = []
        for c_in, c_out in zip(block_channels[:-1], block_channels[1:]):
            blocks.append(nn.Conv2d(c_in, c_in, 3, padding=1))              # 同分辨率
            blocks.append(nn.Conv2d(c_in, c_out, 3, padding=1, stride=2))   # 分辨率减半
        self.blocks = nn.ModuleList(blocks)
        # 最后一层零初始化
        self.conv_out = make_zero_conv(block_channels[-1], out_channels, kernel_size=3)

    def forward(self, cond):
        h = F.silu(self.conv_in(cond))
        for block in self.blocks:
            h = F.silu(block(h))
        return self.conv_out(h)                       # 初始化时恒为 0
```

### 7.2 ControlNet 本体：13 个零卷积

SD 1.5 的 U-Net 编码器往栈里压 12 条 skip（[SD 篇第 7.5 节](/deep-learning/stable-diffusion/#75-sd15downblock2-层存-23-条-skip)的表），ControlNet 就给每条 skip 配一个 1×1 零卷积，通道数一一对应，再给中间层配一个：

| 残差 | 来源（拷贝里的位置） | shape（512×512） |
|---|---|---|
| 1 | `conv_in`（已加上条件） | `[B, 320, 64, 64]` |
| 2、3、4 | DownBlock 1 的两层、下采样 | `[B, 320, 64, 64]` ×2，`[B, 320, 32, 32]` |
| 5、6、7 | DownBlock 2 的两层、下采样 | `[B, 640, 32, 32]` ×2，`[B, 640, 16, 16]` |
| 8、9、10 | DownBlock 3 的两层、下采样 | `[B, 1280, 16, 16]` ×2，`[B, 1280, 8, 8]` |
| 11、12 | DownBlock 4 的两层 | `[B, 1280, 8, 8]` ×2 |
| mid | MidBlock | `[B, 1280, 8, 8]` |

```python
class SD15ControlNet(nn.Module):
    def __init__(self, unet, cond_channels=3):
        super().__init__()
        # 1. 复制 U-Net 的前半段：时间 MLP、conv_in、4 个 DownBlock、MidBlock
        self.time_mlp = copy.deepcopy(unet.time_mlp)
        self.conv_in = copy.deepcopy(unet.conv_in)
        self.down_blocks = copy.deepcopy(unet.down_blocks)
        self.mid_block = copy.deepcopy(unet.mid_block)
        # 2. 条件编码器（新建，最后一层零初始化）
        self.cond_embedding = ControlNetConditioningEmbedding(cond_channels)
        # 3. 12 条 skip 各一个零卷积，通道和 U-Net 的 skip 一一对应；mid 再一个
        skip_channels = [320] * 4 + [640] * 3 + [1280] * 5
        self.zero_convs = nn.ModuleList([make_zero_conv(c) for c in skip_channels])
        self.mid_zero_conv = make_zero_conv(1280)

    def forward(self, sample, timesteps, encoder_hidden_states, cond, scale=1.0):
        timesteps = torch.as_tensor(timesteps, device=sample.device)
        timesteps = timesteps.reshape(-1).expand(sample.shape[0])
        temb = self.time_mlp(sinusoidal_timestep_embedding(timesteps, 320).to(sample.dtype))
        # x + Z(c)：条件在 conv_in 之后加入
        x = self.conv_in(sample) + self.cond_embedding(cond)
        skips = [x]
        for block in self.down_blocks:
            x, new_skips = block(x, temb, encoder_hidden_states)       # 文本也送进拷贝
            skips.extend(new_skips)
        x = self.mid_block(x, temb, encoder_hidden_states)
        # r_1 … r_12
        down_residuals = [scale * zc(s) for zc, s in zip(self.zero_convs, skips)]
        mid_residual = scale * self.mid_zero_conv(x)                                 # r_mid
        return down_residuals, mid_residual
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 4–8 行（复制前半段）**：用 `copy.deepcopy` 从预训练 `unet` 独立复制 `time_mlp`、`conv_in`、`down_blocks` 和 `mid_block`，不复制 `up_blocks` 与 `conv_out`。拷贝保留预训练权重作为起点，同时拥有独立参数空间。
- **第 10 行（条件编码器）**：`ControlNetConditioningEmbedding` 在像素空间把 `[B, 3, 512, 512]` 的条件图经 3 次 `stride=2` 下采样压到 `[B, 320, 64, 64]`，最后一层是 3×3 零卷积，保证初始输出恒为 0。
- **第 12–14 行（12 + 1 个零卷积）**：`skip_channels = [320]*4 + [640]*3 + [1280]*5` 与 SD 1.5 U-Net 编码器压栈的 12 条 skip 通道数严格对齐（`conv_in` 1 条 + 4 个 DownBlock 共 11 条）；再加上 `mid_zero_conv(1280)`，合共 13 个 1×1 零卷积。
- **第 17–19 行（时间步广播与编码）**：将标量或一维 `timesteps` 规范成 `[B]` 并生成正弦时间嵌入，通过拷贝自己的 `time_mlp` 投影，使控制分支可以学出与原 U-Net 不同的时间响应。
- **第 21 行（输入端注入）**：`self.conv_in(sample) + self.cond_embedding(cond)` 实现[式 (1)](#eq-1)里的 $$x + \mathcal{Z}(c;\Theta_{z1})$$；初始时后一项为 0，进入拷贝编码器的特征与原 U-Net 完全一致。
- **第 22–26 行（收集 skip 并传入文本条件）**：`skips` 先存入融合条件后的 `conv_in` 输出，再依次穿过 4 个 `down_blocks` 和 `mid_block`。注意 `encoder_hidden_states` 同样送进拷贝里的 cross-attention，使残差同时感知文本语义与空间条件。
- **第 28–30 行（零卷积 + 缩放）**：12 条 skip 和 `mid_block` 输出分别经过对应的零卷积并乘上 `scale`，返回 `down_residuals` 与 `mid_residual`，等待按[式 (2)](#eq-2)加回冻结 U-Net。

</details>

冻结的 U-Net 只需要在前向里多两处加法。Diffusers 的 `UNet2DConditionModel` 就是用 `down_block_additional_residuals` 和 `mid_block_additional_residual` 两个参数接收它们：

```python
def unet_forward_with_control(unet, sample, timesteps, encoder_hidden_states,
                              down_residuals=None, mid_residual=None):
    """SD 篇 7.8 节的 SD15UNet.forward，只多了两处加法"""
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

检查 shape 和零初始化（用 16×16 的小 latent，条件图相应是 128×128）：

```python
unet = SD15UNet().eval()
controlnet = SD15ControlNet(unet)            # 先复制
unet.requires_grad_(False)                   # 再冻结
print(sum(p.numel() for p in controlnet.parameters()))     # 361279120

z = torch.randn(1, 4, 16, 16)
context = torch.randn(1, 77, 768)
cond = torch.rand(1, 3, 128, 128)            # 条件图是 latent 的 8 倍大
with torch.no_grad():
    down_res, mid_res = controlnet(z, 500, context, cond)
    # (320,16,16)×3, (320,8,8), (640,8,8)×2, ...
    print([tuple(r.shape[1:]) for r in down_res])
    same = torch.equal(unet_forward_with_control(unet, z, 500, context, down_res, mid_res),
                       unet(z, 500, context))
print(same)                                  # True：第 0 步和原 U-Net 完全一样
```

参数量：

| 部分 | 参数量 |
|---|---|
| 复制的前半段（时间 MLP、conv_in、4 个 DownBlock、MidBlock） | 348,712,960 |
| 条件编码器 | 1,086,480 |
| 13 个零卷积 | 11,479,680 |
| **合计** | **361,279,120**（约为 U-Net 8.6 亿的 42%） |

> **易错点**
>
> 1. **条件图不进 VAE。** 条件图直接以像素形式（`[0, 1]`）进入 ControlNet 自己的条件编码器；只有目标图像要经过 VAE 编码成 latent。尺寸必须正好是 latent 的 8 倍，否则加到 `conv_in` 输出上时对不齐。
> 2. **ControlNet 也看文本。** 拷贝里的 cross-attention（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)和[SD 篇第 6.5 节](/deep-learning/stable-diffusion/#65-spatial-cross-attention把文本注入特征图)）照样接收 `encoder_hidden_states`。所以同一张边缘图，prompt 不同，残差也不同。
> 3. **残差的个数、顺序、通道、分辨率必须和 U-Net 的 skip 一一对应。** 想换一个层数或通道不同的 base（例如 SDXL），ControlNet 必须从那个 base 重新复制、重新训练，不能只改 ControlNet 的配置。SD 1.5 的 ControlNet 也不能直接接到 SD 2.x 上（文本维度从 768 变成 1024）。
> 4. **最低分辨率的 DownBlock 4 没有 attention，它的两个残差也来自 ResBlock**，这和 base U-Net 完全一致，因为拷贝就是照着它复制的。

## 8. 推理：control scale、CFG 与它们的组合

### 8.1 control scale 和 CFG 是两个独立的旋钮

| | 控制什么 | 作用位置 | 典型值 |
|---|---|---|---|
| control scale $$s$$ | 条件图的约束强度 | 残差乘 $$s$$ 再加回 U-Net | 0.5～1.5（默认 1） |
| CFG scale $$w$$ | 文本的作用强度 | 两次噪声预测的线性组合 | 7.5 |

两者同时使用时，默认做法是**有条件和无条件两次 U-Net 前向都加上同一份控制残差**：

<span id="eq-5"></span>

$$
\hat\epsilon = \epsilon_\theta(z_t, t, c_{\text{neg}}, c_{\text{f}}) + w\,\big(\epsilon_\theta(z_t, t, c_{\text{text}}, c_{\text{f}}) - \epsilon_\theta(z_t, t, c_{\text{neg}}, c_{\text{f}})\big) \tag{5}
$$

于是条件图同时影响两个分支，CFG（见[DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）放大的只是“文本带来的差异”，空间结构由两边共同的残差决定。

### 8.2 Guess mode：没有 prompt 时怎么办

如果完全不给 prompt（只给条件图），[式 (5)](#eq-5)两个分支的文本都是空串，CFG 无从放大，ControlNet 也失去了文本提示。论文给的方案（Diffusers 里叫 `guess_mode=True`）是：

1. **只给有条件分支加残差**，无条件分支不加，这样 CFG 放大的就是“条件图带来的差异”；
2. 但这样放大太猛，于是**按分辨率给残差加权**：越浅（分辨率越高）的残差权重越小。论文的权重是 $$w_i = 64 / h_i$$ 的思路（$$h_i$$ 是该层的边长）；Diffusers 的实现是从 0.1 到 1.0 按对数均匀分布的 13 个系数，依次乘到 12 个 skip 残差和中间层残差上。

```python
# guess mode 下的残差权重（Diffusers 的做法）：浅层小、深层大
scales = torch.logspace(-1, 0, 13)          # [0.1, 0.12, ..., 1.0]
# down_residuals = [r * s for r, s in zip(down_residuals, scales[:12])]
# mid_residual = mid_residual * scales[12]
# 并且只加到 CFG 的有条件那一半 batch 上
```

这时 ControlNet 要自己从条件图“猜”出内容（例如从一张房间的深度图猜出这是卧室），所以叫 guess mode。

<details class="callout" markdown="1">
<summary markdown="span">推导与直觉：常规 CFG 为何两边都加残差，而 Guess Mode 只加一边还要衰减浅层？</summary>

把常规模式（[式 (5)](#eq-5)）与 Guess Mode 的噪声预测并排对照，差异一目了然：

$$
\begin{aligned}
\hat\epsilon_{\text{std}} &= \epsilon_\theta(z_t, t, c_{\text{neg}}, c_{\text{f}}) + w\,\Big(\epsilon_\theta(z_t, t, c_{\text{text}}, c_{\text{f}}) - \epsilon_\theta(z_t, t, c_{\text{neg}}, c_{\text{f}})\Big), \\
\hat\epsilon_{\text{guess}} &= \epsilon_\theta(z_t, t, \varnothing, \varnothing) + w\,\Big(\epsilon_\theta(z_t, t, \varnothing, c_{\text{f}}) - \epsilon_\theta(z_t, t, \varnothing, \varnothing)\Big).
\end{aligned}
$$

- **常规模式（正交解耦）**：括号内的两项都带同一份条件图 $$c_{\text{f}}$$，相减后空间约束的公共基线抵消，CFG 系数 $$w$$ 放大的纯粹是**给定布局下文本带来的语义增量**，因此 $$w$$（管文本）与 $$s$$（管结构）互不干扰。
- **空 prompt 的退化**：一旦 $$c_{\text{text}} = c_{\text{neg}} = \varnothing$$，常规模式括号内恒为 $$0$$，CFG 彻底失效，单靠未放大的条件预测很难从稀疏线稿“脑补”出丰富语义。
- **Guess Mode 的权衡**：去掉无条件分支里的残差后，CFG 改为放大**条件图 $$c_{\text{f}}$$ 相对纯无条件生成的差异**，把语义推理能力拉了回来；但 $$w \approx 7.5$$ 同样会把高频 skip 残差放大 7.5 倍，导致画面过度锐化、出现“描边感”。用 `torch.logspace(-1, 0, 13)` 把浅层高分辨率（64×64）残差压到 $$0.1$$、深层低分辨率（8×8）保持 $$1.0$$，就能在保留高层语义“猜测”的同时避免浅层边缘过冲。

</details>

### 8.3 只在一段时间步里施加控制

早期的反向步骤决定整体布局，后期决定细节。Diffusers 的 `control_guidance_start` / `control_guidance_end` 让 ControlNet 只在采样进度的一个区间里起作用（例如 0～0.6：先把结构定下来，后面放开让模型自由补细节）：

```python
def control_scale_at(step_index, num_steps, scale, start=0.0, end=1.0):
    progress = step_index / num_steps                # 0 = 第一步（噪声最大），接近 1 = 最后一步
    return scale if start <= progress < end else 0.0
```

### 8.4 多个 ControlNet

同时用姿态、深度、边缘时，每种条件用自己的 ControlNet，**同一位置的残差加权求和**后再加回 U-Net：

<span id="eq-6"></span>

$$
\begin{aligned}
\tilde h_i &= h_i + \sum_k s_k\, r_i^{(k)}, \\
\tilde h_{\text{mid}} &= h_{\text{mid}} + \sum_k s_k\, r_{\text{mid}}^{(k)}
\end{aligned} \tag{6}
$$

```python
def combine_residuals(controlnets, conds, scales, sample, t, text):
    total_down, total_mid = None, None
    for net, cond, s in zip(controlnets, conds, scales):
        down, mid = net(sample, t, text, cond, scale=s)              # 每个已经乘了自己的 s_k
        if total_down is None:
            total_down = down
        else:
            total_down = [a + b for a, b in zip(total_down, down)]
        total_mid = mid if total_mid is None else total_mid + mid
    return total_down, total_mid
```

> **易错点**
>
> 1. **多个条件图必须来自同一个空间布局。** 姿态说人在左边、边缘图说人在右边，残差互相抵消，结果往往两边都不像，还容易出伪影。冲突时调低次要条件的 $$s_k$$，或者让它只在部分时间步起作用。
> 2. **control scale 太大会“描边”。** 结构跟得很死，但纹理和光影变差，甚至把条件图的线条直接画进图里；太小则不听条件图。$$s$$ 不改变参数，可以每次推理随意调。
> 3. **每多一个 ControlNet，每一步就多一次“半个 U-Net”的前向。** 两个 ControlNet 时，推理计算量大约是原来的两倍。

## 9. 用 Diffusers 训练和推理

### 9.1 推理

```python
import cv2
import numpy as np
import torch
from PIL import Image
from diffusers import (ControlNetModel, StableDiffusionControlNetPipeline,
                       UniPCMultistepScheduler)

# 1. 准备条件图：Canny 边缘，单通道复制成 3 通道
#    范围 [0, 255] 的 PIL 图（pipeline 内部会除以 255）
image = np.array(Image.open("input.png").convert("RGB").resize((512, 512)))
edges = cv2.Canny(image, 100, 200)                          # [512, 512]，0 或 255
cond_image = Image.fromarray(np.stack([edges] * 3, axis=-1))

# 2. 加载：SD 1.5 的完整仓库 + 一个 Canny ControlNet
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=controlnet,
    torch_dtype=torch.float16,
).to("cuda")
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)   # 20 步左右就够

# 3. 生成
out = pipe(
    prompt="a futuristic building at sunset, high quality",
    negative_prompt="blurry, low quality",
    image=cond_image,
    num_inference_steps=20,
    guidance_scale=7.5,                       # CFG，管文本
    controlnet_conditioning_scale=1.0,        # control scale，管条件图
    control_guidance_start=0.0, control_guidance_end=1.0,
    generator=torch.Generator("cpu").manual_seed(0),
).images[0]
```

多个 ControlNet 时，`controlnet` 传一个列表，`image` 和 `controlnet_conditioning_scale` 也传相同长度的列表，pipeline 内部就是 [8.4 节](#84-多个-controlnet)的加权求和。 [[3]](#ref-3)

### 9.2 训练一步

和 SD 的训练一步（[SD 篇第 8 节](/deep-learning/stable-diffusion/#8-训练一步)）相比，只多了 ControlNet 的前向，以及把它的输出传给冻结的 U-Net：

```python
import torch
import torch.nn.functional as F
from diffusers import ControlNetModel

# controlnet = ControlNetModel.from_unet(unet)      # 从 U-Net 复制前半段，零卷积自动初始化为 0
# vae / text_encoder / unet 都 requires_grad_(False)
# 优化器只放 controlnet.parameters()

def controlnet_sd_training_step(batch, vae, text_encoder, unet, controlnet,
                                noise_scheduler):
    # batch["pixel_values"]: 目标图像 [B, 3, 512, 512]，范围 [-1, 1]
    # batch["conditioning_pixel_values"]: 条件图 [B, 3, 512, 512]，范围 [0, 1]
    # batch["input_ids"]: [B, 77]，其中一部分 caption 已被换成空串（见易错点 2）
    # 下面这部分和残差无关，可以 no_grad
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
    pred = unet(noisy, t, encoder_hidden_states=text,                # 冻结，但不能 no_grad
                down_block_additional_residuals=down_res,
                mid_block_additional_residual=mid_res).sample
    return F.mse_loss(pred.float(), noise.float())                   # SD 1.5 是 ε-prediction
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 5 行（权重初始化）**：`ControlNetModel.from_unet(unet)` 会自动深拷贝 `unet` 的前半段并零初始化 13 个零卷积与条件编码器末层，省去手动对齐通道和先复制后冻结的样板代码。
- **第 15–18 行（冻结编码放进 `no_grad`）**：VAE 编码目标图像和 CLIP 编码文本都**不依赖** `controlnet` 的输出，包进 `torch.no_grad()` 可以省掉这两大模块的中间激活显存；注意 `latents` 必须乘上 `vae.config.scaling_factor`（SD 1.5 为 `0.18215`），把 latent 方差拉回约 1。
- **第 20–23 行（前向加噪）**：采样高斯噪声与随机时间步 `t`，调用 `noise_scheduler.add_noise` 一步算出带噪 latent `z_t`。
- **第 25–27 行（ControlNet 前向）**：同时喂入带噪 latent `noisy`、时间步 `t`、文本特征 `text` 和范围为 $$[0, 1]$$ 的像素空间条件图 `conditioning_pixel_values`，产出 12 条 `down_res` 和 1 条 `mid_res`。
- **第 28–30 行（冻结 U-Net 前向）**：`unet` 参数虽已 `requires_grad_(False)`，但这里**绝不能**加 `torch.no_grad()`——梯度必须穿过冻结的 U-Net 解码器流回 `down_res` 与 `mid_res`，再更新 `controlnet`。
- **第 31 行（损失计算）**：对应[式 (3)](#eq-3)的噪声 MSE。混合精度训练时 `pred` 可能是 fp16/bf16，显式转成 `.float()` 在 fp32 下算 MSE 更稳，避免平方溢出或下溢。

</details>

完整训练（多卡、混合精度、梯度累积、断点续训、验证）建议直接用 Diffusers 官方的 ControlNet 训练脚本，它的核心就是上面这一步。

> **易错点**
>
> 1. **目标图和条件图的数值范围不同。** 目标图要进 VAE，归一化到 $$[-1, 1]$$；条件图进 ControlNet 自己的编码器，Diffusers 约定是 $$[0, 1]$$。弄反了不会报错，只会学不好。
> 2. **训练时随机把一部分 caption 换成空串。** 论文用的比例是 50%（官方脚本里是 `--proportion_empty_prompts`）。这会逼 ControlNet 只靠条件图也能理解画面内容，推理时对 prompt 不完整、不准确更鲁棒，也让 guess mode 成为可能。
> 3. **“突然收敛”。** 论文观察到模型不是逐渐学会听条件图的，而是在某一步（通常不到 1 万步）突然开始遵守条件图，之前生成的图看上去和条件图无关（[6.1 节](#61-突然收敛)在小模型上复现了这个现象）。所以训练前期看不到效果不要急着调参，用固定的验证条件图和种子定期出图观察。
> 4. **学习率要小。** 拷贝是从好权重开始的，论文和官方脚本用 $$10^{-5}$$ 左右；太大会把继承来的特征很快破坏掉。
> 5. **显存。** ControlNet 有 3.6 亿可训练参数，AdamW 还要为每个参数存两份状态。显存不够时依次考虑：梯度检查点（见[大规模训练第 3.4 节](/deep-learning/large-scale-training/#34-激活重计算)）、梯度累积（见[大规模训练第 3.3 节](/deep-learning/large-scale-training/#33-梯度累积)）、混合精度（见[大规模训练第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)）、8-bit Adam、更小的 batch。

## 10. 不同的条件图

ControlNet 的结构和训练目标对所有条件都一样，每种条件训练一个自己的 ControlNet 权重。不同的只是**条件图怎么得到、怎么预处理**：

| 条件 | 怎么得到 | 通道 | 预处理要点 | 约束的是 |
|---|---|---|---|---|
| Canny 边缘 | Canny 算子 | 1（常复制成 3） | 阈值决定细节多少；推理和训练的阈值风格要接近 | 轮廓、局部边缘 |
| 深度 | 单目深度估计（如 MiDaS）或传感器 | 1 | 归一化方式（逐图 min-max、近处亮还是远处亮）必须和训练一致 | 前后关系、整体几何 |
| 人体姿态 | 关键点检测（如 OpenPose）后画成骨架图 | 3 | 骨架颜色编码就是关节的身份，不能乱改 | 人物姿势 |
| 分割图 | 语义分割（如 ADE20K 类别） | 3（颜色编码）或 K（one-hot） | 缩放只能用最近邻，双线性会插出不存在的类别 | 每块区域是什么 |
| 涂鸦 / 线稿 | 用户手绘，或 HED、线稿提取 | 1 | 训练时要对线条做随机加粗、断裂等增强，适应手绘的不规则 | 粗略形状 |
| 法线图 | 法线估计 | 3 | 坐标系约定（哪个通道朝哪）必须一致 | 表面朝向、局部几何 |

```python
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def canny_condition(image_uint8, low=100, high=200):
    """[H, W, 3] uint8 → [1, 3, H, W] float，范围 [0, 1]"""
    edges = cv2.Canny(image_uint8, low, high)                       # [H, W]，0 或 255
    edges = torch.from_numpy(edges).float() / 255.0
    return edges[None, None].repeat(1, 3, 1, 1)


def depth_condition(depth):
    """[B, 1, H, W] 任意尺度的深度 → 逐图归一化到 [0, 1]"""
    d_min = depth.amin(dim=(2, 3), keepdim=True)
    d_max = depth.amax(dim=(2, 3), keepdim=True)
    return (depth - d_min) / (d_max - d_min + 1e-6)


def segmentation_condition(labels, num_classes, size):
    """[B, H, W] 的类别下标 → [B, K, h, w] 的 one-hot；缩放必须用最近邻"""
    labels = F.interpolate(labels[:, None].float(), size=size, mode="nearest")[:, 0].long()
    return F.one_hot(labels, num_classes).permute(0, 3, 1, 2).float()
```

> **易错点**
>
> 1. **训练和推理用同一个预处理器。** 用 MiDaS 深度训练的 ControlNet，推理时换成另一个深度估计器，深度的尺度和细节风格都不同，效果会明显下降。
> 2. **条件图的错误会原样传给结果。** 姿态检测把手腕检测错了，生成的手就是错的；ControlNet 会忠实地服从一张错的条件图。
> 3. **条件图分辨率要和输出一致**（SD 1.5 是 512×512，即 latent 的 8 倍），pipeline 会自动缩放，但缩放方式（尤其是分割图）要注意。

## 11. 相关方法

| 方法 | 条件 | 注入方式 | 特点 |
|---|---|---|---|
| ControlNet | 空间条件图 | 复制前半个 U-Net，13 个零卷积残差 | 控制最强；参数和推理开销最大（+42% 参数，每步多半个 U-Net） |
| [T2I-Adapter](/deep-learning/t2i-adapter/) | 空间条件图 | 一个小卷积网络产生多尺度特征，加到 U-Net 编码器上 | 约 7700 万参数；特征和时间步无关，整条采样链只算一次 |
| ControlNet-XS、ControlLoRA | 空间条件图 | 更小的控制分支，或在拷贝上用 [LoRA](/deep-learning/lora/#4-lora-的公式) | 用少得多的参数接近 ControlNet 的效果 |
| [IP-Adapter](/deep-learning/ip-adapter/) | 参考图像（风格、身份） | 新增一组 cross-attention 读图像特征，和文本的 cross-attention 并联 | 管“像什么”，不管像素对齐的结构；可以和 ControlNet 同时用 |
| Uni-ControlNet、ControlNet-Union | 多种条件 | 一个网络同时接收多种条件 | 省掉“每种条件一个模型” |

## 12. 总结

| 环节 | 做法 | 要点 |
|---|---|---|
| 结构 | 冻结原 U-Net；复制编码器和中间层作为可训练拷贝；拷贝的输出经零卷积加到 skip 和中间层 | SD 1.5：12 条 skip + 1 个中间层，13 个零卷积 |
| 条件输入 | 小卷积网络把条件图降到 latent 分辨率，经零卷积加到拷贝的输入 | 条件图不进 VAE，范围 $$[0, 1]$$ |
| 初始化 | 零卷积的权重和偏置全为 0 | 第 0 步和原模型逐位相同；零权重仍有梯度 |
| 训练 | 噪声 MSE 不变，只训练 ControlNet；50% 置空 prompt | 会出现“突然收敛” |
| 推理 | 采样器不变；control scale 缩放残差，CFG 管文本 | 可以多个 ControlNet 叠加，可以只在部分时间步施加 |
| 代价 | SD 1.5 上约 3.61 亿参数（U-Net 的 42%），每步多算半个 U-Net | 更轻的替代：T2I-Adapter、ControlNet-XS |
| 本文实验 | FashionMNIST 上的 Canny ControlNet | 约 300 步突然起飞；零初始化比随机初始化早一倍起飞；scale 从 0 到 2，边缘 F1（8 张）从 0.68 到 0.97 |

## 13. 自检

1. 为什么不直接微调整个扩散模型，或者把条件图拼接到输入上？
2. ControlNet 为什么复制原 U-Net 的编码器，而不是新建一个随机初始化的网络？
3. 零卷积的输出起初恒为 0，它为什么还能学？[第 4.4 节](#44-全零的权重为什么还能学)手算的一步 SGD 后 $$W$$ 是多少？
4. 训练第一步里，零卷积前面的拷贝能得到梯度吗？为什么？
5. 什么是“突然收敛”？训练前几百步样本没有变化，说明代码有问题吗？
6. 本文实验里把输出零卷积换成随机初始化，结果有什么不同？在 SD 这样的大模型上影响可能更大，为什么？
7. control scale 和 CFG 的 guidance scale 分别控制什么？
8. 为什么训练时要以 50% 的概率置空文本（或类别）条件？
9. 先冻结 U-Net 再 `deepcopy` 会出什么问题？
10. ControlNet 和 T2I-Adapter（见[T2I-Adapter 篇第 4 节](/deep-learning/t2i-adapter/#4-结构和公式)）、IP-Adapter（见[IP-Adapter 篇第 4 节](/deep-learning/ip-adapter/#4-结构和公式)）各自适合什么条件？

<details markdown="1">
<summary>参考答案</summary>

1. 直接微调需要大量配对数据，小数据上容易过拟合、破坏预训练学到的生成能力，而且每种条件都要存一整份模型。拼接到输入要改第一层的结构，新加的通道从随机初始化开始，同样会扰动原模型。ControlNet 冻结原模型，只学一个从 0 开始的增量。
2. 拷贝从原模型的权重出发，已经会从带噪图像里提取有用的多尺度特征，只需学会“怎样结合条件图”；新建的网络要从头学这些，慢得多，对小数据也更不稳定。
3. 权重的梯度是输出梯度乘以输入，和权重本身无关，只要输入不为 0 就有梯度。$$W = (-0.05, -0.1)$$。
4. 得不到。梯度要乘上零卷积的权重才能往回传，第一步时它是 0。零卷积更新为非零之后，拷贝才开始得到梯度。
5. 训练中样本长时间几乎不受条件图影响，然后在很短的步数内突然学会按条件生成。前几百步不变是零初始化的正常表现，不代表代码错；判断代码要看初始输出是否等于原模型、零卷积是否有非零梯度。
6. 随机初始化时第 0 步的输出已经被随机残差扰动，起飞时间晚了一倍多，后期能追上。大模型上 13 路随机残差同时加进每一层 skip，初始扰动大得多，可能直接破坏生成质量，训练要先“修复”这些损坏。
7. control scale 乘在控制残差上，决定条件图的影响有多强；CFG 组合有文本和无文本两次预测，决定文本的影响有多强。两者相互独立。
8. 逼 ControlNet 只看条件图也能认出要画什么，不依赖文本；这样推理时 prompt 简单甚至为空，控制也有效（guess mode）。
9. `deepcopy` 会把 `requires_grad=False` 一起复制过去，拷贝也被冻结，ControlNet 什么也学不到。应当先复制、再冻结原模型。
10. ControlNet：像素对齐的空间条件（边缘、深度、姿态、分割），控制最强、开销最大。T2I-Adapter：同样是空间条件，更轻，适合对控制精度要求不高或要叠加多种条件时。IP-Adapter：参考图像的风格、身份等“像什么”的信息，不管像素对齐。

</details>

## 14. 要点回顾

- **ControlNet 解决什么问题？** 在不损坏预训练扩散模型的前提下，加入像素对齐的空间条件（边缘、深度、姿态、分割等）。文本管“画什么”，条件图管“怎么摆”。
- **结构是什么？** 冻结原 U-Net；复制它的编码器和中间层作为可训练拷贝，额外接收条件图；拷贝在每个分辨率的输出经过零卷积，作为残差加到原 U-Net 的 skip 连接和中间层输出上。最终的噪声预测仍由冻结的解码器输出。
- **为什么零初始化？** 保证训练第 0 步模型和原模型逐位相同，训练从一个好的起点出发，不会被随机残差破坏。全零权重也能学：$$\partial\mathcal{L}/\partial W = (\partial\mathcal{L}/\partial y)\,x^\top$$ 和 $$W$$ 无关；但第一步时零卷积前面的参数梯度为 0，梯度是逐渐向前传开的。
- **为什么复制而不是新建？** 拷贝从原模型的权重出发，已经会提取有用的视觉特征，只需学会“如何结合条件图”，比从头训练快得多、对小数据也更稳。
- **训练和采样改了什么？** 训练目标还是噪声 MSE，只训练 ControlNet；采样器完全不变，只是噪声预测多了一个条件图输入。50% 的 caption 置空，训练中会出现“突然收敛”。
- **SD 1.5 上多大？** 条件编码器把 512×512 的条件图降到 64×64；12 条 skip + 1 个中间层共 13 个残差；约 3.61 亿参数，是 U-Net 的 42%。
- **control scale 和 CFG 的区别？** 前者缩放控制残差，管条件图的强度；后者组合有、无文本条件的两次预测，管文本的强度。guess mode 只给有条件分支加残差，并按分辨率加权。
- **常见的坑？** 先冻结再 `deepcopy` 会让拷贝也被冻结；冻结的 U-Net 前向不能放进 `no_grad`；`model.train()` 会把冻结部分也切到训练模式；条件图不进 VAE，范围是 $$[0, 1]$$；残差的数量、通道、分辨率必须和 base 的 skip 一一对应。
