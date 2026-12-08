---
date: 2026-11-28 03:33:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [Transformer, ViT, CLIP, Multimodal]
keywords: >-
  ViT, Vision Transformer, patch embedding, CLIP, contrastive learning, InfoNCE, zero-shot classification, SigLIP, self-supervised learning, MAE, masked image modeling, DINO, DINOv2, self-distillation, registers, REPA, PyTorch.
summary: >-
  ViT 把图像切成 patch 当作 token，用标准 Transformer 做图像分类；CLIP 用一个 ViT 图像编码器和一个 Transformer 文本编码器，在 4 亿对网络图文上做对比学习，得到图文对齐的向量空间，可以直接用文字做零样本分类。本文介绍两者要解决的问题和历史背景、ViT 的 patch embedding / [CLS] / 位置编码 / 数据量与归纳偏置、CLIP 的双塔结构 / 对称对比损失 / 可学习温度 / 零样本分类和提示集成，给出从零实现的 PyTorch 代码（ViT 与 torchvision 输出完全一致，CLIP 参数量与官方模型一致），在 FashionMNIST 上做 ViT 和 CNN 的数据量对比、位置编码可视化和一个迷你 CLIP；再介绍只用图像训练的自监督方法 MAE（遮挡重建）和 DINO / DINOv2（自蒸馏、居中和锐化、寄存器）以及它们和 CLIP 怎么选，最后梳理 CLIP 在 Stable Diffusion、IP-Adapter、LLaVA 中的用法和 OpenCLIP、SigLIP 等后续工作。
layout: note
title: "ViT 与 CLIP：把图像变成 token，再用文字监督视觉"
description: "Vision Transformer and CLIP from scratch: why they exist, patch embedding, CLS token and position embeddings, data size versus inductive bias, the two-tower contrastive model with a learned temperature, zero-shot classification, verified PyTorch implementations, FashionMNIST experiments, self-supervised ViTs (MAE, DINO, DINOv2) and when to use them instead of CLIP, and how CLIP is used in Stable Diffusion, IP-Adapter and LLaVA."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124;stroke:none}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;fill:#475467}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# ViT 与 CLIP：把图像变成 token，再用文字监督视觉

ViT 把图像切成 patch，每个 patch 当作一个 token 送进 Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)）；后面的 [DiT](/deep-learning/dit/) 篇会用到这个做法。[Stable Diffusion](/deep-learning/stable-diffusion/) 篇会用到 CLIP 的文本编码器，[IP-Adapter](/deep-learning/ip-adapter/) 篇会用到 CLIP 的图像编码器。这两个模型是近几年视觉和多模态模型的基础，本文把它们完整地讲一遍，并在第 6 节补充两种只用图像训练的自监督方法 MAE 和 DINO / DINOv2：后者的特征在本站的评测指标、三维生成等文章里经常出现。

- **ViT**（Vision Transformer，Dosovitskiy 等，2021）[[1]](#ref-1)：几乎不加修改地把 NLP 的 Transformer encoder 用在图像分类上。它说明了卷积不是视觉模型必需的，数据足够多时，Transformer 的效果超过 CNN。
- **CLIP**（Contrastive Language-Image Pre-training，Radford 等，2021）[[2]](#ref-2)：一个图像编码器（ViT 或 ResNet）加一个文本编码器（Transformer），在 4 亿对网络图文上用对比学习训练，让配对的图和文的向量靠近。训练好之后，不需要任何标注样本，只要写出类别名就能分类（零样本分类）；它的两个编码器也被大量生成模型和多模态模型直接拿来用。

本文沿用 ViT 论文的记号：patch 大小 $$p$$，token 数 $$N$$，隐藏维度 $$D$$，层数 $$L$$，batch 大小 $$B$$（对应关系见[第 2 节](#2-符号约定)）；后面的 [DiT](/deep-learning/dit/) 篇沿用本文的记号。

## 参考资料

本文主要参考 ViT 原论文 [1] 和 CLIP 原论文 [2]，CLIP 的实现细节对照官方代码 [3]；DeiT [4] 用于说明 ViT 在小数据上的训练方法，OpenCLIP 的缩放研究 [5] 和 SigLIP [6] 用于[第 7 节](#7-后续发展)的后续工作；[第 6 节](#6-自监督视觉表征mae-与-dino)的自监督方法主要参考 MAE [7]、DINO [8]、DINOv2 [9] 和寄存器 [10] 的原论文，对比学习的前身参考 SimCLR [11] 和 MoCo [12]，并用到 iBOT [13]、REPA [14] 和 DINOv3 [15]。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] ViT**：Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR 2021. [arxiv.org/abs/2010.11929](https://arxiv.org/abs/2010.11929)。patch embedding、[CLS]、位置编码、模型配置和数据量实验都来自这篇。
- <a id="ref-2"></a>**[2] CLIP**：Radford et al. *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021. [arxiv.org/abs/2103.00020](https://arxiv.org/abs/2103.00020)。双塔结构、对比损失、零样本分类、提示工程和鲁棒性实验都来自这篇。
- <a id="ref-3"></a>**[3] CLIP 官方代码**：[openai/CLIP](https://github.com/openai/CLIP)。`clip/model.py` 是整个模型，本文的实现按它逐模块对应。
- <a id="ref-4"></a>**[4] DeiT**：Touvron et al. *Training data-efficient image transformers & distillation through attention*. ICML 2021. [arxiv.org/abs/2012.12877](https://arxiv.org/abs/2012.12877)。只用 ImageNet-1k、靠强数据增强和蒸馏把 ViT 训好。
- <a id="ref-5"></a>**[5] OpenCLIP 缩放**：Cherti et al. *Reproducible scaling laws for contrastive language-image learning*. CVPR 2023. [arxiv.org/abs/2212.07143](https://arxiv.org/abs/2212.07143)。在公开的 LAION 数据上复现并放大 CLIP，代码为 [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip)。
- <a id="ref-6"></a>**[6] SigLIP**：Zhai et al. *Sigmoid Loss for Language Image Pre-Training*. ICCV 2023. [arxiv.org/abs/2303.15343](https://arxiv.org/abs/2303.15343)。把 softmax 对比损失换成逐对的 sigmoid 损失。
- <a id="ref-7"></a>**[7] MAE**：He et al. *Masked Autoencoders Are Scalable Vision Learners*. CVPR 2022. [arxiv.org/abs/2111.06377](https://arxiv.org/abs/2111.06377)。随机遮挡、不对称编码器–解码器、归一化像素目标、遮挡比例和线性探针 / 微调的对比都来自这篇。
- <a id="ref-8"></a>**[8] DINO**：Caron et al. *Emerging Properties in Self-Supervised Vision Transformers*. ICCV 2021. [arxiv.org/abs/2104.14294](https://arxiv.org/abs/2104.14294)。学生–教师自蒸馏、多裁剪、居中和锐化、注意力图和 k-NN 结果都来自这篇。
- <a id="ref-9"></a>**[9] DINOv2**：Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*. TMLR 2024. [arxiv.org/abs/2304.07193](https://arxiv.org/abs/2304.07193)。LVD-142M 数据整理、DINO + iBOT + KoLeo 的训练目标、Sinkhorn-Knopp 居中和蒸馏到小模型都来自这篇。
- <a id="ref-10"></a>**[10] 寄存器**：Darcet et al. *Vision Transformers Need Registers*. ICLR 2024. [arxiv.org/abs/2309.16588](https://arxiv.org/abs/2309.16588)。高范数伪影 token 的现象和加寄存器的修复方法。
- <a id="ref-11"></a>**[11] SimCLR**：Chen et al. *A Simple Framework for Contrastive Learning of Visual Representations*. ICML 2020. [arxiv.org/abs/2002.05709](https://arxiv.org/abs/2002.05709)。用数据增强产生正样本、batch 内其他图像做负样本的对比学习。
- <a id="ref-12"></a>**[12] MoCo**：He et al. *Momentum Contrast for Unsupervised Visual Representation Learning*. CVPR 2020. [arxiv.org/abs/1911.05722](https://arxiv.org/abs/1911.05722)。负样本队列和参数滑动平均的 momentum encoder。
- <a id="ref-13"></a>**[13] iBOT**：Zhou et al. *iBOT: Image BERT Pre-Training with Online Tokenizer*. ICLR 2022. [arxiv.org/abs/2111.07832](https://arxiv.org/abs/2111.07832)。在教师给出的 patch 特征上做掩码预测，DINOv2 的 patch 级损失来自这篇。
- <a id="ref-14"></a>**[14] REPA**：Yu et al. *Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think*. ICLR 2025. [arxiv.org/abs/2410.06940](https://arxiv.org/abs/2410.06940)。把扩散 Transformer 的中间特征和 DINOv2 特征对齐来加速训练。
- <a id="ref-15"></a>**[15] DINOv3**：Siméoni et al. *DINOv3*. 2025. [arxiv.org/abs/2508.10104](https://arxiv.org/abs/2508.10104)。更大规模的 DINO 系列模型和保住密集特征质量的 Gram anchoring。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景：ViT 和 CLIP 各自要解决的问题 | 从“2020 年之前的视觉模型”到“用自然语言做监督”，以及两者在生成模型里的位置 |
| 2 | 符号约定 | 沿用 ViT 论文的 $$D$$、$$N$$，和全站记号的对应关系 |
| 3 | ViT：patch embedding、[CLS]、位置编码、Transformer block、完整代码和验证、模型配置 | patch embedding 就是 $$k = s = p$$ 的卷积；实现与 torchvision 输出完全一致 |
| 4 | CLIP：双塔结构、文本编码器、对称对比损失、可学习温度、零样本分类和提示集成、代码和验证 | 对称 InfoNCE，$$1/\tau \le 100$$；参数量与官方模型一致 |
| 5 | 实验（FashionMNIST）：ViT 和 CNN 的数据量对比、位置编码学到了什么、一个迷你 CLIP | 小数据下 CNN 更好；一维位置编码学出二维结构；只靠图文配对学会分类 |
| 6 | 自监督视觉表征：为什么要自监督、MAE、DINO、DINOv2 和寄存器、三者怎么选及在本站的用法 | MAE 遮 75% 重建像素，适合做初始化；DINO 用 EMA 教师加居中和锐化防止坍缩；DINOv2 的冻结 patch 特征适合密集任务 |
| 7 | 后续发展：OpenCLIP、SigLIP、EVA-CLIP，以及 CLIP 在生成模型里的具体用法 | SigLIP 用逐对 sigmoid 损失；SD、IP-Adapter、LLaVA 用 CLIP 的不同输出 |
| 8–10 | 总结、自检、要点回顾 | |

### 前置知识

- **Transformer encoder**：self-attention、多头注意力、LayerNorm（见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)）、残差（见[神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-残差连接)）和前馈网络。见 [Transformer](/deep-learning/transformer-study/)。ViT 只用 encoder；CLIP 的文本编码器也是 encoder 结构，但加了 causal mask（每个 token 只看自己和前面的 token，见[LLM 基础第 5.2 节](/deep-learning/llm-basics/#52-因果掩码)）。
- **Patchify**：把 $$p \times p$$ 的小块展平再线性映射成一个 token，等价于核大小和步长都为 $$p$$ 的卷积。见 [DiT 第 4.1 节](/deep-learning/dit/#41-patchify)。
- **CLIP 在生成模型里的位置**：SD 1.x 用 CLIP ViT-L/14 的文本编码器把 prompt 变成 $$77 \times 768$$ 的向量，见 [Stable Diffusion 拆解第 3 节](/deep-learning/stable-diffusion/#3-文本编码tokenizer--clip)；IP-Adapter 用 CLIP 图像编码器提取参考图特征，见 [IP-Adapter 第 4 节](/deep-learning/ip-adapter/#4-结构和公式)。本文讲这两个编码器是怎样训练出来的、为什么它们的向量“懂画面”。
- **交叉熵**（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)、[数学基础第 7.1 节](/deep-learning/math-foundation/#71-熵和交叉熵)）**和 softmax**（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）：CLIP 的损失就是把相似度矩阵的每一行（和每一列）当作一个分类问题做交叉熵。
- **点积与余弦相似度**（见[数学基础第 12.1 节](/deep-learning/math-foundation/#121-形状点积与余弦相似度)）：将向量做 $$L_2$$ 归一化后再求点积，等价于余弦相似度，取值落在 $$[-1, 1]$$；CLIP 用它度量图文相似度，[第 5.2 节](#52-位置编码学到了什么)也用它分析位置编码学到的空间结构。

## 1. 背景
本节介绍 ViT 和 CLIP 各自要解决的问题和做法。熟悉这两个模型的读者可以直接阅读[第 0 节](#0-全文路线)，从[第 2 节](#2-符号约定)的符号约定开始。

### 1.1 为什么要有 ViT

#### 1.1.1 2020 年之前的视觉模型

从 2012 年的 AlexNet 到 2020 年，图像分类、检测、分割的主干几乎都是 CNN（VGG、ResNet、EfficientNet 等）。同一时期，NLP 在 2017 年之后全面换成了 Transformer，并且出现了 BERT、GPT 这种“在海量数据上预训练、再迁移到下游任务”的范式，模型越大效果越好。

视觉领域也尝试过把注意力引入 CNN，大致有两类：

- **在 CNN 里加注意力模块**：如 Non-local Networks、SENet、把 ResNet 的部分卷积换成自注意力。主干仍然是 CNN。
- **直接在像素上做自注意力**：每个像素当作一个 token。一张 $$224 \times 224$$ 的图有 50176 个像素，全局注意力矩阵有约 25 亿个元素，算不动；于是只能做局部窗口注意力或稀疏注意力（如 Stand-Alone Self-Attention、Axial Attention），需要专门实现，在硬件上跑不快，规模也做不大。

#### 1.1.2 ViT 的做法

ViT [[1]](#ref-1) 的出发点是**尽量不改 Transformer**，直接复用 NLP 的模型和训练基础设施：

1. 把 $$224 \times 224$$ 的图切成 $$16 \times 16$$ 的小块，得到 $$14 \times 14 = 196$$ 个 patch。序列长度从 50176 降到 196，全局注意力就算得动了。
2. 每个 patch 展平成 $$16 \times 16 \times 3 = 768$$ 维，线性映射成一个 token，相当于 NLP 里的一个词。论文标题 *An Image is Worth 16x16 Words* 说的就是这件事。
3. 在序列前面加一个可学习的 [CLS] token（和 BERT 一样），加上可学习的位置编码，送进标准 Transformer encoder，最后用 [CLS] 的输出做分类。

除了切 patch 这一步，模型里没有任何针对图像的设计。

#### 1.1.3 归纳偏置和数据量

CNN 的结构里写了两个关于图像的先验（**归纳偏置**）：

- **局部性**：卷积核只看邻近的像素，“相邻像素相关”不需要学；
- **平移等变性**：同一个卷积核在所有位置共享，“一个边缘出现在哪里都是边缘”不需要学。

ViT 里几乎没有这些先验：只有切 patch 时用到了二维结构，位置编码是从随机初始化开始学的，patch 之间的空间关系全部要从数据中学到。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="卷积只看局部邻域，自注意力每个 token 从第一层就能看到全图">
  <defs><marker id="ah1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#2b6cb0"/></marker></defs>
  <text x="190" y="22" text-anchor="middle">卷积（CNN）</text>
  <g transform="translate(80,40)">
    <g stroke="#d0d5dd" fill="#f8fafc">
      <rect x="0" y="0" width="28" height="28"/><rect x="28" y="0" width="28" height="28"/><rect x="56" y="0" width="28" height="28"/><rect x="84" y="0" width="28" height="28"/><rect x="112" y="0" width="28" height="28"/><rect x="140" y="0" width="28" height="28"/><rect x="168" y="0" width="28" height="28"/>
      <rect x="0" y="28" width="28" height="28"/><rect x="28" y="28" width="28" height="28"/><rect x="56" y="28" width="28" height="28"/><rect x="84" y="28" width="28" height="28"/><rect x="112" y="28" width="28" height="28"/><rect x="140" y="28" width="28" height="28"/><rect x="168" y="28" width="28" height="28"/>
      <rect x="0" y="56" width="28" height="28"/><rect x="28" y="56" width="28" height="28"/><rect x="56" y="56" width="28" height="28"/><rect x="84" y="56" width="28" height="28"/><rect x="112" y="56" width="28" height="28"/><rect x="140" y="56" width="28" height="28"/><rect x="168" y="56" width="28" height="28"/>
      <rect x="0" y="84" width="28" height="28"/><rect x="28" y="84" width="28" height="28"/><rect x="56" y="84" width="28" height="28"/><rect x="84" y="84" width="28" height="28"/><rect x="112" y="84" width="28" height="28"/><rect x="140" y="84" width="28" height="28"/><rect x="168" y="84" width="28" height="28"/>
      <rect x="0" y="112" width="28" height="28"/><rect x="28" y="112" width="28" height="28"/><rect x="56" y="112" width="28" height="28"/><rect x="84" y="112" width="28" height="28"/><rect x="112" y="112" width="28" height="28"/><rect x="140" y="112" width="28" height="28"/><rect x="168" y="112" width="28" height="28"/>
      <rect x="0" y="140" width="28" height="28"/><rect x="28" y="140" width="28" height="28"/><rect x="56" y="140" width="28" height="28"/><rect x="84" y="140" width="28" height="28"/><rect x="112" y="140" width="28" height="28"/><rect x="140" y="140" width="28" height="28"/><rect x="168" y="140" width="28" height="28"/>
    </g>
    <rect x="28" y="28" width="84" height="84" fill="#2b6cb0" fill-opacity="0.18" stroke="#2b6cb0" stroke-width="2"/>
    <rect x="56" y="56" width="28" height="28" fill="#2b6cb0"/>
    <rect x="112" y="84" width="84" height="84" fill="#d9822b" fill-opacity="0.15" stroke="#d9822b" stroke-width="2" stroke-dasharray="5 3"/>
    <rect x="140" y="112" width="28" height="28" fill="#d9822b"/>
  </g>
  <text x="190" y="228" text-anchor="middle" class="sm">每个输出只看 3×3 邻域；两个位置用同一个卷积核</text>
  <text x="190" y="244" text-anchor="middle" class="sm">远处的信息要靠一层层堆叠才能传过来</text>
  <text x="570" y="22" text-anchor="middle">自注意力（ViT）</text>
  <g transform="translate(470,40)">
    <g stroke="#d0d5dd" fill="#f8fafc">
      <rect x="0" y="0" width="48" height="40"/><rect x="50" y="0" width="48" height="40"/><rect x="100" y="0" width="48" height="40"/><rect x="150" y="0" width="48" height="40"/>
      <rect x="0" y="42" width="48" height="40"/><rect x="50" y="42" width="48" height="40"/><rect x="100" y="42" width="48" height="40"/><rect x="150" y="42" width="48" height="40"/>
      <rect x="0" y="84" width="48" height="40"/><rect x="50" y="84" width="48" height="40"/><rect x="100" y="84" width="48" height="40"/><rect x="150" y="84" width="48" height="40"/>
      <rect x="0" y="126" width="48" height="40"/><rect x="50" y="126" width="48" height="40"/><rect x="100" y="126" width="48" height="40"/><rect x="150" y="126" width="48" height="40"/>
    </g>
    <rect x="50" y="42" width="48" height="40" fill="#2b6cb0"/>
    <g stroke="#2b6cb0" stroke-width="1.3" opacity="0.75">
      <line x1="74" y1="62" x2="24" y2="20"/><line x1="74" y1="62" x2="174" y2="20"/><line x1="74" y1="62" x2="124" y2="62"/><line x1="74" y1="62" x2="174" y2="104"/><line x1="74" y1="62" x2="24" y2="146"/><line x1="74" y1="62" x2="174" y2="146"/><line x1="74" y1="62" x2="124" y2="146"/><line x1="74" y1="62" x2="24" y2="104"/>
    </g>
  </g>
  <text x="570" y="228" text-anchor="middle" class="sm">每个 patch token 在第一层就和所有 token 做注意力</text>
  <text x="570" y="244" text-anchor="middle" class="sm">谁和谁相关、相邻 patch 是否相似，全部从数据中学</text>
</svg>
<figcaption>卷积把“局部性”和“平移等变”写进了结构；ViT 没有这些先验，要靠数据学出来。</figcaption>
</figure>

这带来了 ViT 论文最重要的实验结论 [[1]](#ref-1)：

- **只在 ImageNet-1k（128 万张）上预训练**：ViT 不如同等规模的 ResNet（BiT），而且更大的 ViT-L 反而不如 ViT-B，说明数据不够时大模型会过拟合（见[神经网络基础第 3.3.1 节](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)）。
- **在 ImageNet-21k（1400 万张）上预训练**：两者相当。
- **在 JFT-300M（3 亿张）上预训练**：ViT 超过 ResNet。ViT-H/14 在 ImageNet 上达到 88.55% 的 top-1，高于当时最好的 BiT-L（87.54%），而预训练计算量约为后者的四分之一（2.5k 对 9.9k TPUv3 核·天）。

论文的结论是：**数据少时，卷积的归纳偏置很有用；数据足够多时，从数据中学习这些规律就够了，而且学到的更灵活。** [第 5.1 节](#51-vit-和-cnn数据量的影响)在 FashionMNIST 上用 1k、6k、60k 张图做了一个小实验，看看在这种“数据少”的规模下两种结构的差别。

#### 1.1.4 之后怎样让 ViT 在小数据上也能用

ViT 的结论一度被理解为“ViT 必须用 3 亿张图预训练”。后续工作说明，问题主要出在训练方法上：

- **DeiT** [[4]](#ref-4)：只用 ImageNet-1k，加上强数据增强（RandAugment、Mixup、CutMix、随机擦除）、更强的正则化（stochastic depth：训练时随机跳过整个残差分支，见[神经网络基础第 3.3.2 节](/deep-learning/nn-basics/#332-正则化l2-与-l1)）和更长的训练，ViT-B 达到 81.8%；再加上从 CNN 教师蒸馏，达到 83.4%，和同等规模的 CNN 相当。
- **分层 ViT**：Swin Transformer 等把局部窗口注意力和逐级下采样加回来，相当于重新引入一部分卷积的先验，更适合检测、分割这类需要多尺度特征的任务。
- **自监督预训练**：MAE（遮住 75% 的 patch 让模型重建）、DINO / DINOv2（学生网络去匹配参数滑动平均得到的教师网络）让 ViT 不需要标注就能从大量图像中学到好的特征，见[第 6 节](#6-自监督视觉表征mae-与-dino)。

反过来，ConvNeXt（2022）把 CNN 按 ViT 的训练方法和一些结构细节“现代化”之后，在 ImageNet 规模上和 Swin 打成平手。所以在 ImageNet 这个规模上，两种结构的差距很大一部分来自训练方法；ViT 真正明显的优势在更大的规模和多模态上。

#### 1.1.5 ViT 适合什么场景

| 场景 | 更适合 | 原因 |
|---|---|---|
| 数据少（几万张以内）、算力少、从头训练 | CNN | 卷积先验相当于“免费”的知识，收敛快 |
| 大规模预训练（千万到数十亿张） | ViT | 先验不再是优势，Transformer 随规模提升更稳定 |
| 多模态（图文、视频、语言模型接图像） | ViT | 输出就是 token 序列，可以直接和文本 token 拼在一起 |
| 检测、分割等密集预测 | 分层 ViT 或 CNN | 需要多尺度特征；普通 ViT 只有一种分辨率 |
| 手机等端侧设备、实时推理 | CNN 或小 ViT | 卷积在端侧硬件上优化成熟，注意力随 token 数平方增长 |
| 扩散模型主干（大规模） | DiT（ViT 结构） | 见 [DiT](/deep-learning/dit/) 背景一节 |

今天，ViT 是大多数视觉基础模型的主干：CLIP、DINOv2、SAM 的图像编码器（MAE 预训练的 ViT-H）、LLaVA（见[LLaVA 篇第 3 节](/deep-learning/llava/#3-整体结构)）等多模态大模型的视觉部分，以及 DiT 系列生成模型。

### 1.2 为什么要有 CLIP

#### 1.2.1 有监督分类的局限

2021 年之前，视觉模型的预训练主要靠有标注的分类数据集：ImageNet-1k 有 1000 个类别、128 万张图，JFT-300M 有约 1.8 万个类别。这种方式有三个局限：

1. **类别是固定的。** 模型只认识训练时的那 1000 个类别。想识别一个新类别（比如“电动滑板车”），需要重新收集标注、重新训练分类头。
2. **标注很贵。** ImageNet 用众包标注了数年。把数据规模再扩大 100 倍，靠人工标注几乎不可能。
3. **类别标签的信息量很少。** 一张图只对应一个类别编号，图里的其他物体、颜色、动作、风格、文字全部被丢掉了。一句描述“一只坐在红色沙发上的黑猫”包含的信息比标签“猫”多得多。

#### 1.2.2 用自然语言做监督

互联网上有大量现成的“图片 + 配文”（网页的 alt 文本、标题、说明）。如果能直接用这些文字监督视觉模型，就同时解决了上面三个问题：不需要人工标注，规模可以很大；文字可以描述任意概念，不限于固定类别；一句话包含的信息也远多于一个类别编号。

CLIP 之前已经有工作这样尝试（VirTex、ICMLM 用描述生成训练图像特征，ConVIRT 在医学图像上用对比学习），但数据规模都只有十几万到几十万对。Visual N-Grams（2017）做过零样本迁移，在 ImageNet 上只有 11.5% 的准确率。CLIP 的贡献是把规模做大，并找到了效率高的训练目标：

- **数据**：从互联网收集了 4 亿对图文（论文称为 WIT，WebImageText），用约 50 万个查询词保证覆盖面。
- **训练目标：对比学习，而不是生成描述。** 论文比较了三种目标 [[2]](#ref-2)：用 Transformer 语言模型逐词生成描述、预测描述中的词袋（bag of words）、以及对比学习（判断哪张图和哪段文字配对）。在相同计算量下，预测词袋的零样本 ImageNet 准确率提升速度是生成描述的 3 倍，对比学习又是预测词袋的 4 倍。原因是：同一张图可以有无数种合理的描述，逐词生成要求模型猜中具体用词，任务太难；对比学习只要求在一个 batch 里认出“哪段文字是配给这张图的”，难度合适，信号也更直接。

#### 1.2.3 零样本分类：把分类器换成文字

训练好之后，CLIP 有一个图像编码器和一个文本编码器，输出在同一个向量空间里。分类时不需要训练分类头：

1. 把每个类别名写成一句话，比如 “a photo of a dog.”、“a photo of a cat.”，用文本编码器得到每个类别的向量；
2. 用图像编码器得到图像向量；
3. 和哪个类别的向量最相似，就分到哪一类。

文本向量起到了“分类器权重”的作用，而且可以随时用文字定义新的类别。CLIP 的最大模型（ViT-L/14@336px）用这种方式在 ImageNet 上达到 76.2% 的 top-1，和完全在 ImageNet 128 万张有标注图像上训练的 ResNet-50 相当，但一张 ImageNet 的训练图都没有用 [[2]](#ref-2)。更重要的是鲁棒性：在 ImageNet 的分布偏移版本（素描、卡通、对抗筛选的 ImageNet-R、ImageNet-Sketch、ImageNet-A 等）上，零样本 CLIP 的准确率下降远小于在 ImageNet 上有监督训练的模型。

#### 1.2.4 CLIP 的局限

CLIP 论文本身也列出了不少局限 [[2]](#ref-2)，理解它们有助于理解后续工作：

- **细粒度和抽象任务差**：区分车型、花的品种，数物体的个数，判断距离远近，效果都不好。零样本在 MNIST 手写数字上只有 88%，不如在像素上直接训练的逻辑回归。
- **组合关系弱**：后续研究发现 CLIP 的文本向量很多时候接近“词袋”，“马骑着人”和“人骑着马”的向量可能很接近。这也是早期文生图模型经常搞错属性绑定（“红色的方块和蓝色的球”画反颜色）的原因之一。
- **数据有偏**：网络图文带有社会偏见，配文和图像也常常不完全对应。
- **需要非常大的 batch 和算力**：原始 CLIP 用 32768 的 batch，最大的 ViT-L/14 在 256 张 V100 上训练了 12 天。

#### 1.2.5 CLIP 为什么对生成模型重要

CLIP 的价值很大一部分体现在“被别的模型拿来用”：

| 用法 | 用的是哪部分 | 例子 |
|---|---|---|
| 文生图的文本条件 | 文本编码器（逐 token 输出） | SD 1.x（ViT-L/14）、SD 2.x（OpenCLIP ViT-H/14）、SDXL（两个 CLIP 拼接）、SD3 和 FLUX（CLIP + T5） |
| 图像提示 | 图像编码器 | IP-Adapter、DALL·E 2 的 unCLIP 解码器 |
| 多模态大模型的视觉部分 | 图像编码器（逐 patch 输出） | LLaVA（v1 用 CLIP ViT-L/14，LLaVA-1.5 用 ViT-L/14@336） |
| 评价指标 | 两个编码器的相似度 | CLIP score（衡量生成图和 prompt 的匹配程度，见[评测指标篇第 8 节](/deep-learning/metrics/#8-条件生成clip-score)） |
| 开放词表的检测、分割 | 两个编码器 | OWL-ViT、各种 open-vocabulary 分割方法 |

它的文本向量之所以适合指导图像生成，是因为它是和图像一起训练出来的：两段文字的向量接近，意味着它们描述的画面接近，而不只是用词接近。

### 1.3 读完应该知道什么

读完这一节，应该知道：ViT 为什么把图像切成 patch 再交给标准 Transformer、它在小数据上为什么不如 CNN；CLIP 为什么用自然语言做监督、零样本分类是怎么做到的、它在生成模型里被用在哪里；以及在标签和文字之外，为什么还需要只用图像训练的自监督方法。[第 2 节](#2-符号约定)先约定符号，[第 3 节](#3-vit)推导并实现 ViT，[第 4 节](#4-clip)讲 CLIP，[第 5 节](#5-实验fashionmnist)用 FashionMNIST 做实验，[第 6 节](#6-自监督视觉表征mae-与-dino)介绍不需要标签和文字的自监督方法 MAE 和 DINO / DINOv2，[第 7 节](#7-后续发展)梳理 CLIP 的后续工作和它在生成模型里的用法。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape 或取值（ViT-B/16） |
|---|---|---|---|
| $$B$$ | batch 大小（CLIP 里也是一个 batch 的图文对数） | `B` | CLIP 训练时 32768 |
| $$C, H, W$$ | 输入图像的通道数和高宽 | `in_ch`, `img` | $$3, 224, 224$$ |
| $$p$$ | patch 边长 | `patch` | 16 |
| $$N = HW/p^2$$ | patch token 数（不含 [CLS]） | `N`, `self.n` | 196 |
| $$D$$ | Transformer 的隐藏维度 | `dim`, `D` | 768 |
| $$L$$ | block 数 | `depth` | 12 |
| $$h$$ | 注意力头数 | `heads` | 12 |
| $$d_h = D/h$$ | 每个头的维度 | `D // self.h` | 64 |
| $$\mathbf{z}_\ell$$ | 第 $$\ell$$ 个 block 的输出 | `x` | $$B \times (1+N) \times D$$ |
| $$E$$ | CLIP 共享向量空间的维度 | `embed` | ViT-B/32 为 512，ViT-L/14 为 768 |
| $$\mathbf{u}_i, \mathbf{v}_j$$ | 第 $$i$$ 张图、第 $$j$$ 段文字的归一化向量，$$\lVert\mathbf{u}_i\rVert = \lVert\mathbf{v}_j\rVert = 1$$ | `u`, `v` | $$B \times E$$ |
| $$\tau$$，$$s = 1/\tau$$ | 温度和它的倒数（logit 缩放） | `logit_scale` 是 $$\log s$$ | 初始 $$\tau = 0.07$$，$$s \le 100$$ |

和全站记号的对应关系：本文沿用 ViT 论文的写法，$$D$$ 就是全站的 Transformer 宽度 $$d$$，$$N$$（加上 [CLS] 是 $$1+N$$）就是序列长度 $$T$$；$$h$$、$$d_h = D/h$$、$$B$$ 与全站相同，注意力的缩放分母是 $$\sqrt{d_h}$$。[DiT](/deep-learning/dit/) 篇的 $$p$$、$$N$$、$$D$$、$$L$$ 和本文相同。ViT 论文用 $$P$$ 表示 patch 边长，和本文只有大小写的差别。

## 3. ViT

### 3.1 整体结构

<figure class="ddpm-fig">
<svg viewBox="0 0 760 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="ViT 的结构：切 patch、线性映射、加 CLS 和位置编码、L 个 Transformer block、取 CLS 输出分类">
  <defs><marker id="ah2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <g transform="translate(14,92)">
    <rect x="0" y="0" width="96" height="96" fill="#e6eef8" stroke="#2b6cb0"/>
    <g stroke="#2b6cb0" stroke-width="1"><line x1="24" y1="0" x2="24" y2="96"/><line x1="48" y1="0" x2="48" y2="96"/><line x1="72" y1="0" x2="72" y2="96"/><line x1="0" y1="24" x2="96" y2="24"/><line x1="0" y1="48" x2="96" y2="48"/><line x1="0" y1="72" x2="96" y2="72"/></g>
  </g>
  <text x="62" y="80" text-anchor="middle" class="sm">图像 C×H×W</text>
  <text x="62" y="206" text-anchor="middle" class="sm">切成 N 个 p×p 块</text>
  <line x1="116" y1="140" x2="150" y2="140" stroke="#667085" marker-end="url(#ah2)"/>
  <rect x="154" y="112" width="96" height="56" rx="8" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="202" y="135" text-anchor="middle">线性映射</text>
  <text x="202" y="153" text-anchor="middle" class="mono">Conv k=s=p</text>
  <line x1="250" y1="140" x2="280" y2="140" stroke="#667085" marker-end="url(#ah2)"/>
  <g transform="translate(286,60)">
    <rect x="0" y="0" width="22" height="22" fill="#fde7d0" stroke="#d9822b"/>
    <rect x="0" y="26" width="22" height="22" fill="#e6eef8" stroke="#2b6cb0"/>
    <rect x="0" y="52" width="22" height="22" fill="#e6eef8" stroke="#2b6cb0"/>
    <rect x="0" y="78" width="22" height="22" fill="#e6eef8" stroke="#2b6cb0"/>
    <text x="11" y="122" text-anchor="middle" class="sm">⋮</text>
    <rect x="0" y="136" width="22" height="22" fill="#e6eef8" stroke="#2b6cb0"/>
    <text x="34" y="16" class="sm">[CLS]</text>
    <text x="34" y="66" class="sm">patch 1…N</text>
    <text x="-4" y="184" class="sm">+ 位置编码</text>
    <text x="-4" y="200" class="mono">(1+N)×D</text>
  </g>
  <line x1="372" y1="140" x2="402" y2="140" stroke="#667085" marker-end="url(#ah2)"/>
  <rect x="406" y="44" width="160" height="196" rx="10" fill="#ffffff" stroke="#98a2b3" stroke-dasharray="5 3"/>
  <text x="486" y="36" text-anchor="middle" class="sm">重复 L 次（Pre-LN）</text>
  <rect x="426" y="60" width="120" height="30" rx="6" fill="#f2f4f7" stroke="#98a2b3"/><text x="486" y="80" text-anchor="middle">LayerNorm</text>
  <rect x="426" y="98" width="120" height="30" rx="6" fill="#e6eef8" stroke="#2b6cb0"/><text x="486" y="118" text-anchor="middle">多头自注意力</text>
  <text x="486" y="144" text-anchor="middle" class="mono">+ 残差</text>
  <rect x="426" y="152" width="120" height="30" rx="6" fill="#f2f4f7" stroke="#98a2b3"/><text x="486" y="172" text-anchor="middle">LayerNorm</text>
  <rect x="416" y="190" width="140" height="30" rx="6" fill="#e6eef8" stroke="#2b6cb0"/><text x="486" y="210" text-anchor="middle">MLP（4D，GELU）</text>
  <text x="486" y="234" text-anchor="middle" class="mono">+ 残差</text>
  <line x1="566" y1="140" x2="596" y2="140" stroke="#667085" marker-end="url(#ah2)"/>
  <rect x="600" y="112" width="70" height="56" rx="8" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="635" y="135" text-anchor="middle">LN</text>
  <text x="635" y="153" text-anchor="middle" class="sm">取 [CLS]</text>
  <line x1="670" y1="140" x2="694" y2="140" stroke="#667085" marker-end="url(#ah2)"/>
  <rect x="698" y="112" width="54" height="56" rx="8" fill="#fde7d0" stroke="#d9822b"/>
  <text x="725" y="135" text-anchor="middle">Linear</text>
  <text x="725" y="153" text-anchor="middle" class="sm">类别</text>
  <text x="380" y="280" text-anchor="middle" class="sm">除了第一步切 patch，其余部分和 BERT 的 encoder 完全一样；CLIP 的图像编码器把最后的 Linear 换成到共享空间的投影</text>
</svg>
<figcaption>ViT 的结构。</figcaption>
</figure>

用公式写，ViT 的前向过程是 [[1]](#ref-1)：

<span id="eq-1"></span>

$$
\begin{aligned}
\mathbf{z}_0 &= [\,\mathbf{x}_{\text{cls}};\ \mathbf{x}_p^1 \mathbf{E};\ \mathbf{x}_p^2 \mathbf{E};\ \cdots;\ \mathbf{x}_p^N \mathbf{E}\,] + \mathbf{E}_{\text{pos}}, & \mathbf{E} &\in \mathbb{R}^{(p^2 C) \times D},\ \mathbf{E}_{\text{pos}} \in \mathbb{R}^{(1+N) \times D} \\
\mathbf{z}'_\ell &= \mathrm{MSA}(\mathrm{LN}(\mathbf{z}_{\ell-1})) + \mathbf{z}_{\ell-1}, & \ell &= 1, \dots, L \\
\mathbf{z}_\ell &= \mathrm{MLP}(\mathrm{LN}(\mathbf{z}'_\ell)) + \mathbf{z}'_\ell, & \ell &= 1, \dots, L \\
\mathbf{y} &= \mathrm{LN}(\mathbf{z}_L^0)
\end{aligned} \tag{1}
$$

其中 $$\mathbf{x}_p^i \in \mathbb{R}^{p^2 C}$$ 是第 $$i$$ 个 patch 展平后的向量，$$\mathbf{z}_L^0$$ 是最后一层 [CLS] 位置的输出，分类头是作用在 $$\mathbf{y}$$ 上的线性层（预训练时论文用一个隐藏层的 MLP，微调时换成单个线性层）。

### 3.2 Patch embedding

“展平 $$p \times p \times C$$ 的块再乘矩阵 $$\mathbf{E}$$”和“核大小、步长都为 $$p$$ 的卷积”（卷积层定义见[神经网络基础第 4.1.1 节](/deep-learning/nn-basics/#411-卷积层)）是同一个运算：卷积核在每个不重叠的块上做一次点积，输出通道数就是 $$D$$。所有实现（包括 torchvision 和 OpenAI CLIP）都用卷积来写，因为它不需要手动 reshape。

```python
patch_embed = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
x = patch_embed(img)                 # (B, D, H/p, W/p)
x = x.flatten(2).transpose(1, 2)     # (B, N, D)，按行优先顺序排列 patch
```

<details class="callout" markdown="1">
<summary markdown="span">深入一问：为什么 <code>Conv2d(C, D, kernel_size=p, stride=p)</code> 与“展平 patch + <code>Linear</code>”严格等价？</summary>

设单张输入图像为 $$\mathbf{X} \in \mathbb{R}^{C \times H \times W}$$（假设 $$p$$ 整除 $$H, W$$），切成 $$g_h \times g_w = (H/p) \times (W/p)$$ 个互不重叠的 $$p \times p$$ 小块。对于网格坐标 $$(r, c)$$ 处的第 $$i = r g_w + c$$ 个 patch，其像素切片为 $$X_{k,\, rp+u,\, cp+v}$$（$$0 \le k < C,\ 0 \le u, v < p$$）。

对核大小与步长均为 $$p$$、权重为 $$\mathbf{W} \in \mathbb{R}^{D \times C \times p \times p}$$、偏置为 $$\mathbf{b} \in \mathbb{R}^{D}$$ 的二维卷积，第 $$d$$ 个输出通道在 $$(r, c)$$ 处的值为：

$$
\begin{aligned}
(\mathrm{Conv2d}(\mathbf{X}))_{d,\, r,\, c}
&= b_d + \sum_{k=0}^{C-1} \sum_{u=0}^{p-1} \sum_{v=0}^{p-1} W_{d, k, u, v}\, X_{k,\, rp+u,\, cp+v} \\
&= b_d + \big\langle \mathrm{vec}(\mathbf{W}_d),\, \mathbf{x}_p^{(r, c)} \big\rangle \\
&= \big(\mathbf{x}_p^{(r, c)} \mathbf{E} + \mathbf{b}\big)_d,
\end{aligned}
$$

其中 $$\mathbf{x}_p^{(r, c)} \in \mathbb{R}^{p^2 C}$$ 是按相同下标顺序 $$(k, u, v)$$ 展平后的 patch 向量，$$\mathbf{E} \in \mathbb{R}^{(p^2 C) \times D}$$ 的第 $$d$$ 列就是展平后的第 $$d$$ 个卷积核 $$\mathrm{vec}(\mathbf{W}_d)$$。

- **为什么步长必须等于 $$p$$**：当 `stride = p = kernel_size` 时，卷积窗口刚好步进一整块，相邻窗口零重叠，每个像素恰好落入唯一一个 patch，对应式 [(1)](#eq-1) 中把图像切块再逐块投影的操作。
- **参数量与数值完全一致**：两者都包含 $$D \cdot p^2 C$$ 个权重（加偏置时多 $$D$$ 个参数）；把 `Conv2d` 的权重 `reshape(D, -1)` 赋给 `nn.Linear(p*p*C, D)` 后，前向输出逐元素相等。工程上用 `Conv2d` 可以避免显式 `unfold`/复制显存，并直接调用底层优化的卷积算子。

</details>

> **易错点：patch 的排列顺序。** `flatten(2)` 按行优先展开，第 $$i$$ 个 token 对应第 $$i // (W/p)$$ 行、第 $$i \bmod (W/p)$$ 列的 patch。位置编码、可视化和插值都依赖这个顺序，自己 reshape 时顺序搞错，模型照样能训练（位置编码会学成另一种排列），但加载别人的预训练权重时就对不上了。

$$p$$ 的选择决定了 token 数：$$p$$ 减半，$$N$$ 变成 4 倍，注意力的计算量约变成 16 倍。ViT-B/16 和 ViT-B/32 参数量几乎相同（8660 万和 8820 万），但 B/16 每张图约 175 亿次乘加、B/32 约 44 亿次，计算量约是后者的 4 倍，准确率也更高。这和 DiT 里“patch 越小越好、代价是计算量”的结论一样。

### 3.3 [CLS] token

[CLS] 是一个可学习的 $$D$$ 维向量，拼在 patch token 前面。它本身不对应图像的任何位置，经过 $$L$$ 层注意力后，它的输出汇总了所有 patch 的信息，用来做分类。这个设计直接来自 BERT。

另一种做法是对所有 patch token 的输出取平均（global average pooling，GAP），这是 CNN 常用的做法。ViT 论文附录比较过，两者效果相当，但需要不同的学习率 [[1]](#ref-1)。后来的不少模型（如 MAE 微调、DINOv2 的部分用法、SigLIP 的注意力池化）用平均或注意力池化代替 [CLS]。CLIP 的 ViT 图像编码器用 [CLS]。

### 3.4 位置编码

自注意力对输入的顺序是置换等变的：把 token 打乱，输出也只是同样地被打乱。不加位置编码，模型就不知道哪个 patch 在哪里，图像就变成了一个“patch 的集合”。

ViT 用的是**可学习的一维位置编码**：一个 $$(1+N) \times D$$ 的参数矩阵，随机初始化，和模型一起训练，直接加到 token 上。论文附录比较了四种方式：不加位置编码、一维可学习、二维可学习（行和列各一套，拼起来）、相对位置编码。不加位置编码明显更差（ImageNet 少样本评估约 61.4% 对 64.2%），而三种位置编码之间差别很小 [[1]](#ref-1)。论文的解释是：ViT 在 patch 的粒度上工作，$$14 \times 14$$ 的网格很小，模型从一维编码里也能学到二维的空间关系。[第 5.2 节](#52-位置编码学到了什么)会在小模型上看到这一点：学到的位置编码里，同一行、同一列的位置相似度更高。

> **对比 DiT：** DiT 用的是**固定的**二维 sin-cos 位置编码（[DiT 第 4.2 节](/deep-learning/dit/#42-二维-sin-cos-位置编码)），不训练。生成模型经常要在不同分辨率之间切换，固定编码可以直接按新网格计算；现代 DiT（FLUX 等）进一步换成了二维 RoPE（见[Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）。分类模型的 ViT 和 CLIP 用可学习编码。

**换分辨率时的位置编码插值。** 可学习的位置编码和网格大小绑定：在 224 上训练的 ViT-B/16 有 $$14 \times 14$$ 个位置；在 384 上微调时网格变成 $$24 \times 24$$，原来的编码不够用。ViT 的做法是把 $$14 \times 14$$ 的编码当作一张 $$D$$ 通道的图，用二维插值放大到 $$24 \times 24$$（[CLS] 的编码单独保留）。这是 ViT 里除了切 patch 之外唯一用到二维结构的地方。CLIP ViT-L/14@336 也是这样从 224 的模型继续训练得到的。

```python
def interpolate_pos(pos, new_grid):            # pos: (1, 1+g*g, D)
    cls, grid = pos[:, :1], pos[:, 1:]
    g = int(grid.shape[1] ** 0.5)
    grid = grid.reshape(1, g, g, -1).permute(0, 3, 1, 2)          # 当作 D 通道的图
    grid = F.interpolate(grid, size=(new_grid, new_grid), mode="bicubic",
                         align_corners=False)
    return torch.cat([cls, grid.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, -1)], 1)
```

### 3.5 Transformer block

ViT 的 block 是 **Pre-LN** 结构：LayerNorm（见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)）放在注意力和 MLP 之前，残差直接从输入连到输出。原始 Transformer（[Transformer 第 3.6 节](/deep-learning/transformer-study/#36-encoder-中注意力之后的操作)）是 Post-LN，LayerNorm 在残差相加之后。Pre-LN 的残差路径上没有归一化，梯度可以直接传到浅层，深层模型更容易训练，不需要很长的学习率 warmup（见[神经网络基础第 3.2.2 节](/deep-learning/nn-basics/#322-学习率调度)）。之后的 GPT-2、CLIP、DiT 都用 Pre-LN。

MLP 是两层线性层，中间维度为 $$4D$$，激活函数为 GELU（见[神经网络基础第 2.1.3 节](/deep-learning/nn-basics/#213-常用激活函数)）。注意力是标准的多头缩放点积注意力（见[Transformer 第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)与[第 3.5 节](/deep-learning/transformer-study/#35-多头注意力)）：

<span id="eq-2"></span>

$$
\mathrm{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_h}}\right)\mathbf{V}, \qquad d_h = D/h \tag{2}
$$

```python
class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, 3 * dim)          # Q、K、V 的投影合成一个矩阵
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):                # x: (B, N, D)
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(x.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    """Pre-LN：x + MSA(LN(x))，然后 x + MLP(LN(x))"""
    def __init__(self, dim, heads, mlp_ratio=4.0, act=nn.GELU, eps=1e-6):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, eps=eps)
        self.attn = Attention(dim, heads)
        self.ln2 = nn.LayerNorm(dim, eps=eps)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), act(), nn.Linear(hid, dim))

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
        return x + self.mlp(self.ln2(x))
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **`Attention.__init__`**：`self.qkv = nn.Linear(dim, 3 * dim)` 把 $$\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$$ 合并成一次矩阵乘法，减少 kernel 启动开销；`self.proj` 是拼接多头后的输出投影 $$\mathbf{W}_O$$。
- **`q, k, v = ...`**：`self.qkv(x)` 输出 `(B, N, 3D)`，先 `reshape(B, N, 3, h, d_h)` 拆出 3 份和 $$h$$ 个头，再 `permute(2, 0, 3, 1, 4)` 把维度 `3` 提到最前、把头维度 `h` 换到序列维度 `N` 之前，解包得到三个 `(B, h, N, d_h)` 张量，正好匹配 PyTorch 底层注意力算子的输入布局。
- **`F.scaled_dot_product_attention`**：直接计算式 [(2)](#eq-2) 的缩放点积注意力（自动按 $$1/\sqrt{d_h}$$ 缩放，并在支持的硬件上启用 FlashAttention）；传入布尔型 `attn_mask` 时，`True` 表示允许关注、`False` 表示屏蔽。
- **`x.transpose(1, 2).reshape(B, N, D)`**：把 `(B, h, N, d_h)` 先转置为 `(B, N, h, d_h)` 再合并后两维，等价于将 $$h$$ 个头的输出沿通道维拼接后送入 `self.proj`。
- **`Block.forward`**：严格对应式 [(1)](#eq-1) 的两步 Pre-LN 残差更新——先对输入做 `ln1` 再送入自注意力并与原输入 `x` 相加，再做 `ln2` 送入两层 MLP（隐层宽度 `int(dim * mlp_ratio) = 4D`）并加回残差。

</details>

`mask` 参数 ViT 用不到，留给[第 4 节](#4-clip) CLIP 的文本编码器（causal mask）。

| 公式 | 代码 |
|---|---|
| $$\mathbf{Q}, \mathbf{K}, \mathbf{V} = \mathrm{LN}(\mathbf{z})\,[\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V]$$ | `self.qkv(x)` 后 reshape 成 3 份、$$h$$ 个头 |
| $$\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d_h})\mathbf{V}$$ | `F.scaled_dot_product_attention(q, k, v)` |
| $$\mathbf{z}' = \mathrm{MSA}(\mathrm{LN}(\mathbf{z})) + \mathbf{z}$$ | `x = x + self.attn(self.ln1(x))` |
| $$\mathbf{z}'' = \mathrm{MLP}(\mathrm{LN}(\mathbf{z}')) + \mathbf{z}'$$ | `x + self.mlp(self.ln2(x))` |

> **易错点：LayerNorm 的 eps。** torchvision 和原始 JAX 实现的 ViT 用 `eps=1e-6`，OpenAI CLIP 用 PyTorch 默认的 `1e-5`。加载预训练权重时 eps 不对，输出会有小的偏差，在深层逐渐放大。本文的 `Block` 把 eps 作为参数，ViT 用 1e-6，CLIP 用 1e-5。

### 3.6 完整模型和验证

#### 最小版本

先用最短的代码看一遍 ViT 的输入端：把一张图切成 patch、加上 [CLS] 和位置编码（形状见本节末尾的手算一遍）。

```python
import torch, torch.nn as nn, torch.nn.functional as F

B, C, H, p, D = 2, 3, 224, 16, 768
x = torch.randn(B, C, H, H)
patch_embed = nn.Conv2d(C, D, kernel_size=p, stride=p)   # 等价于展平 p*p*C 后做 Linear
tok = patch_embed(x).flatten(2).transpose(1, 2)          # (B, 196, 768)
cls = torch.zeros(1, 1, D).expand(B, -1, -1)             # 可学习参数，这里用 0 代替
pos = torch.randn(1, 1 + tok.shape[1], D) * 0.02         # 可学习的位置编码
z0 = torch.cat([cls, tok], dim=1) + pos
print(z0.shape)                                          # torch.Size([2, 197, 768])
```

#### 完整实现和验证

```python
class ViT(nn.Module):
    def __init__(self, img=224, patch=16, in_ch=3, dim=768, depth=12, heads=12,
                 mlp_ratio=4.0, n_classes=1000):
        super().__init__()
        self.n = (img // patch) ** 2
        self.patch_embed = nn.Conv2d(in_ch, dim, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, self.n + 1, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_ratio) for _ in range(depth))
        self.ln = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)               # (B, N, D)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x)[:, 0])                                # 用 [CLS] 分类
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **`self.n` 与 `self.patch_embed`**：按 `img // patch` 算出每边网格数并平方得到 patch 总数 $$N$$；`nn.Conv2d(in_ch, dim, patch, stride=patch)` 一次完成切块与线性投影，输出 `(B, D, H/p, W/p)`。
- **`self.cls` 与 `self.pos`**：`cls` 是形状 `(1, 1, D)` 的全零初始化可学习参数；`pos` 是 `(1, N+1, D)` 的小高斯噪声（标准差 `0.02`），覆盖 `[CLS]` 和全部 $$N$$ 个 patch 位置。
- **`self.patch_embed(x).flatten(2).transpose(1, 2)`**：`flatten(2)` 将后两个空间维 `(H/p, W/p)` 按行优先展平成长度 $$N$$ 的一维序列 `(B, D, N)`，`transpose(1, 2)` 交换维度得到 Transformer 所需的 `(B, N, D)`。
- **`torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos`**：`expand` 在 batch 维按步长 0 广播（不额外拷贝显存），拼在索引 0 处形成 `(B, 1+N, D)`，再广播加上位置编码 `self.pos`，得到式 [(1)](#eq-1) 中的 $$\mathbf{z}_0$$。
- **`self.head(self.ln(x)[:, 0])`**：经过 $$L$$ 个 Pre-LN `Block` 后，先过末端 `LayerNorm`（`eps=1e-6` 与 torchvision 对齐），再通过 `[:, 0]` 取出 `[CLS]` 对应的 $$\mathbf{y} = \mathrm{LN}(\mathbf{z}_L^0)$$ 送入分类头输出 `(B, n_classes)` logits。

</details>

完整代码在 `code/vitclip/vit.py`。为了确认实现正确，`check_vit.py` 把 torchvision 的 `vit_b_16`（随机初始化）的权重逐层复制到上面的模型里，在同一个随机输入上比较输出：

```
max |ours - torchvision| = 0.0
```

两者完全一致。权重名称的对应关系：`conv_proj` → `patch_embed`，`class_token` → `cls`，`encoder.pos_embedding` → `pos`，`encoder.layers.encoder_layer_i.self_attention.in_proj_weight` → `blocks.i.attn.qkv.weight`，`mlp.0 / mlp.3` → `mlp.0 / mlp.2`，`heads.head` → `head`。

#### 手算一遍：ViT-B/16 的张量形状

**ViT-B/16 处理一张 224×224 的图：**

| 步骤 | 张量形状 | 说明 |
|---|---|---|
| 输入 | $$B \times 3 \times 224 \times 224$$ | |
| 切 patch 并线性映射 | $$B \times 196 \times 768$$ | $$14 \times 14$$ 个 patch，每个 $$16 \cdot 16 \cdot 3 = 768$$ 维，映射到 $$D = 768$$ |
| 加 [CLS] 和位置编码 | $$B \times 197 \times 768$$ | 位置编码也是 $$197 \times 768$$ 个可学习参数 |
| 12 个 Transformer block | $$B \times 197 \times 768$$ | 每个头的注意力矩阵是 $$197 \times 197$$ |
| 取 [CLS]，过分类头 | $$B \times 1000$$ | 约 8660 万参数，每张图约 175 亿次乘加 |

### 3.7 模型配置

| 模型 | $$L$$ | $$D$$ | MLP 维度 | 头数 | 论文参数量 | 本文实现（224 输入，1000 类） |
|---|---|---|---|---|---|---|
| ViT-Ti/16（DeiT） | 12 | 192 | 768 | 3 | — | 5.7M |
| ViT-S/16（DeiT） | 12 | 384 | 1536 | 6 | — | 22.1M |
| ViT-B/16 | 12 | 768 | 3072 | 12 | 86M | 86.6M |
| ViT-L/16 | 24 | 1024 | 4096 | 16 | 307M | 304.3M |
| ViT-H/14 | 32 | 1280 | 5120 | 16 | 632M | 632.0M |

论文表 1 只给了 Base、Large、Huge 三种 [[1]](#ref-1)，Tiny 和 Small 来自 DeiT [[4]](#ref-4)。B 和 H 的参数量和论文一致；L 的论文值 307M 比本文实现多约 3M，论文没有说明参数量的计数口径，无法确定差距来自哪里。模型名里的 “/16” 是 patch 大小，同一个模型可以配不同的 patch。

## 4. CLIP

### 4.1 整体结构

<figure class="ddpm-fig">
<svg viewBox="0 0 760 330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="CLIP 的结构：图像编码器和文本编码器分别输出向量，归一化后两两点积得到 B×B 相似度矩阵，对角线为正样本">
  <defs><marker id="ah3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <text x="20" y="46" class="sm">B 张图</text>
  <g transform="translate(20,56)"><rect x="0" y="0" width="34" height="34" fill="#e6eef8" stroke="#2b6cb0"/><rect x="38" y="0" width="34" height="34" fill="#e6eef8" stroke="#2b6cb0"/><rect x="76" y="0" width="34" height="34" fill="#e6eef8" stroke="#2b6cb0"/></g>
  <line x1="134" y1="73" x2="164" y2="73" stroke="#667085" marker-end="url(#ah3)"/>
  <rect x="168" y="48" width="130" height="50" rx="8" fill="#e6eef8" stroke="#2b6cb0"/>
  <text x="233" y="70" text-anchor="middle">图像编码器</text><text x="233" y="88" text-anchor="middle" class="sm">ViT，取 [CLS] → 投影</text>
  <line x1="298" y1="73" x2="328" y2="73" stroke="#667085" marker-end="url(#ah3)"/>
  <text x="334" y="68" class="mono">u = norm(·)</text><text x="334" y="84" class="mono">B×E</text>
  <text x="20" y="196" class="sm">B 段文字</text>
  <g transform="translate(20,206)"><rect x="0" y="0" width="110" height="20" rx="4" fill="#fde7d0" stroke="#d9822b"/><text x="55" y="14" text-anchor="middle" class="sm">“a dog on grass”</text><rect x="0" y="24" width="110" height="20" rx="4" fill="#fde7d0" stroke="#d9822b"/><text x="55" y="38" text-anchor="middle" class="sm">“a red car”</text></g>
  <line x1="134" y1="226" x2="164" y2="226" stroke="#667085" marker-end="url(#ah3)"/>
  <rect x="168" y="201" width="130" height="50" rx="8" fill="#fde7d0" stroke="#d9822b"/>
  <text x="233" y="223" text-anchor="middle">文本编码器</text><text x="233" y="241" text-anchor="middle" class="sm">causal mask，取 [EOT]</text>
  <line x1="298" y1="226" x2="328" y2="226" stroke="#667085" marker-end="url(#ah3)"/>
  <text x="334" y="221" class="mono">v = norm(·)</text><text x="334" y="237" class="mono">B×E</text>
  <g transform="translate(470,60)">
    <text x="90" y="-14" text-anchor="middle" class="sm">logits = s · u vᵀ（B×B）</text>
    <g stroke="#d0d5dd" fill="#f8fafc">
      <rect x="0" y="0" width="44" height="44"/><rect x="46" y="0" width="44" height="44"/><rect x="92" y="0" width="44" height="44"/><rect x="138" y="0" width="44" height="44"/>
      <rect x="0" y="46" width="44" height="44"/><rect x="46" y="46" width="44" height="44"/><rect x="92" y="46" width="44" height="44"/><rect x="138" y="46" width="44" height="44"/>
      <rect x="0" y="92" width="44" height="44"/><rect x="46" y="92" width="44" height="44"/><rect x="92" y="92" width="44" height="44"/><rect x="138" y="92" width="44" height="44"/>
      <rect x="0" y="138" width="44" height="44"/><rect x="46" y="138" width="44" height="44"/><rect x="92" y="138" width="44" height="44"/><rect x="138" y="138" width="44" height="44"/>
    </g>
    <g fill="#2b6cb0"><rect x="0" y="0" width="44" height="44"/><rect x="46" y="46" width="44" height="44"/><rect x="92" y="92" width="44" height="44"/><rect x="138" y="138" width="44" height="44"/></g>
    <g class="mono"><text x="22" y="27" text-anchor="middle" style="fill:#fff">u₁·v₁</text><text x="68" y="27" text-anchor="middle">u₁·v₂</text><text x="68" y="73" text-anchor="middle" style="fill:#fff">u₂·v₂</text><text x="114" y="119" text-anchor="middle" style="fill:#fff">u₃·v₃</text><text x="160" y="165" text-anchor="middle" style="fill:#fff">u₄·v₄</text></g>
    <text x="192" y="26" class="sm">← 每行：图 i 在</text><text x="192" y="42" class="sm">B 段文字里选 i</text>
    <text x="0" y="206" class="sm">↑ 每列：文字 j 在 B 张图里选出 j</text>
    <text x="0" y="224" class="sm">对角线是正样本，其余 B²−B 个都是负样本</text>
  </g>
  <line x1="420" y1="78" x2="462" y2="110" stroke="#667085" marker-end="url(#ah3)"/>
  <line x1="420" y1="226" x2="462" y2="190" stroke="#667085" marker-end="url(#ah3)"/>
  <text x="380" y="314" text-anchor="middle" class="sm">s = exp(logit_scale) = 1/τ 是可学习的标量；损失 = (行方向交叉熵 + 列方向交叉熵) / 2</text>
</svg>
<figcaption>CLIP 的训练：两个编码器各自把图和文映射到同一个 E 维空间，配对的图文（对角线）相似度要高于同一个 batch 里所有不配对的组合。</figcaption>
</figure>

CLIP 是一个**双塔**（dual encoder）模型：图像和文字各有一个编码器，互不交互，只在最后通过点积比较。这和后来的多模态大模型（图像 token 和文本 token 在同一个 Transformer 里交互）不同。双塔的好处是可以分别预先算好所有图像和所有文字的向量，检索时只需要做一次矩阵乘法。

### 4.2 图像编码器

CLIP 训练了 5 个 ResNet 和 3 个 ViT 版本 [[2]](#ref-2)，效果最好、后来被广泛使用的是 ViT 版本。它和[第 3 节](#3-vit)的 ViT 有四处小差别（对照官方代码 [[3]](#ref-3)）：

1. patch embedding 的卷积**没有 bias**；
2. 加位置编码之后、进入 Transformer 之前，多一个 LayerNorm（`ln_pre`）；
3. 激活函数用 **QuickGELU**：$$x \cdot \sigma(1.702x)$$，是 GELU 的近似；
4. 最后取 [CLS] 的输出，过 `ln_post`，再乘一个 $$D \times E$$ 的投影矩阵（没有 bias）映射到共享空间，代替分类头。

```python
class ImageEncoder(nn.Module):
    def __init__(self, img=224, patch=32, in_ch=3, dim=768, depth=12, heads=12, embed=512):
        super().__init__()
        n = (img // patch) ** 2
        self.patch_embed = nn.Conv2d(in_ch, dim, patch, stride=patch, bias=False)
        self.cls = nn.Parameter(torch.randn(dim) * dim ** -0.5)
        self.pos = nn.Parameter(torch.randn(n + 1, dim) * dim ** -0.5)
        self.ln_pre = nn.LayerNorm(dim)
        self.tower = Tower(dim, depth, heads)            # L 个 Block，QuickGELU，eps=1e-5
        self.ln_post = nn.LayerNorm(dim)
        self.proj = nn.Parameter(torch.randn(dim, embed) * dim ** -0.5)

    def forward(self, x):                                # (B, C, H, W) -> (B, E)
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), 1, -1), x], 1) + self.pos
        x = self.tower(self.ln_pre(x))
        return self.ln_post(x[:, 0]) @ self.proj
```

> **易错点：IP-Adapter 和 LLaVA 用的不是同一个输出。** 上面的 `forward` 返回的是投影后的全局向量（$$E$$ 维），这是 CLIP 训练时用来做对比的。IP-Adapter（基础版）用的就是这个全局向量；IP-Adapter Plus 和 LLaVA**（见[多模态 LLM：LLaVA 第 4.2 节](/deep-learning/llava/#42-取哪些特征倒数第二层的全部-patch)）**用的是倒数第二层**所有 patch token** 的输出（$$N \times D$$，没有经过 `ln_post` 和投影），因为它们需要空间细节。

### 4.3 文本编码器

文本编码器是一个 12 层、宽度 512（ViT-L/14 版本为 768）、8 个头的 Transformer，结构和 GPT-2 类似 [[2]](#ref-2)：

- **分词**：小写化的字节级 BPE（见[LLM 基础第 4.2 节](/deep-learning/llm-basics/#42-bpe-的训练)），词表 49408 个（包括起始符 `[SOT]` 和结束符 `[EOT]`），序列最长 77 个 token。超出截断；不足时 OpenAI 官方的 `clip.tokenize` 补 0，Hugging Face 的 `CLIPTokenizer`（SD 1.x 用的就是它，见[Stable Diffusion 拆解第 3.3 节](/deep-learning/stable-diffusion/#33-tokenizer77-个位置)）用 `[EOT]` 的 id 49407 补齐。`[EOT]` 是词表中下标最大的 token（49407）。
- **causal mask**：每个 token 只能看到自己和前面的 token。论文说保留它是为了以后可以加语言建模的目标；它带来的结果是，只有最后一个有效 token 看到了整句话。
- **取 [EOT] 位置的输出**：经过最后的 LayerNorm（`ln_final`）后，取 `[EOT]` 位置的向量（因为 causal mask，只有它看到了全句），乘投影矩阵得到 $$E$$ 维的文本向量。

```python
class TextEncoder(nn.Module):
    def __init__(self, vocab=49408, ctx=77, dim=512, depth=12, heads=8, embed=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Parameter(torch.randn(ctx, dim) * 0.01)
        self.tower = Tower(dim, depth, heads)
        self.ln_final = nn.LayerNorm(dim)
        self.proj = nn.Parameter(torch.randn(dim, embed) * dim ** -0.5)
        self.register_buffer("mask", torch.ones(ctx, ctx, dtype=torch.bool).tril(),
                             persistent=False)

    def forward(self, ids):                              # (B, L) int -> (B, E)
        L = ids.shape[1]
        x = self.tok(ids) + self.pos[:L]
        x = self.ln_final(self.tower(x, self.mask[:L, :L]))
        eot = ids.argmax(-1)                             # [EOT] 的下标最大
        return x[torch.arange(len(x)), eot] @ self.proj
```

> **易错点：`ids.argmax(-1)` 找 [EOT] 的前提。** 官方代码用 `argmax` 找 `[EOT]` 的位置，依赖“`[EOT]` 是词表中下标最大的 token”。padding 也用 49407 时（Hugging Face 的分词器），`argmax` 返回第一个最大值的位置，仍然是真正的 `[EOT]`。自己换分词器（比如[第 5.3 节](#53-一个迷你-clip)的词级分词器）时，必须把 `[EOT]` 放在词表最后，否则取到的是别的 token 的输出，模型照样能训练，但效果变差，而且很难发现。

> **易错点：Stable Diffusion 用的是逐 token 输出，不是这里的 $$E$$ 维向量。** SD 1.x 取的是 `ln_final` 之后全部 77 个位置的输出（$$77 \times 768$$），送给 U-Net 的 cross-attention（[Stable Diffusion 拆解第 3.4 节](/deep-learning/stable-diffusion/#34-clip-文本编码器保留全部-77-个向量)）；SD 2.x 用的是 OpenCLIP ViT-H 倒数第二层的输出。上面 `forward` 的最后一行（取 `[EOT]`、乘投影）只在对比训练和 SDXL 的 “pooled” 文本向量里用到。

### 4.4 对称对比损失和可学习温度

一个 batch 有 $$B$$ 对图文。把两个编码器的输出归一化为单位向量 $$\mathbf{u}_i, \mathbf{v}_j$$（点积即余弦相似度，见[数学基础第 12.1 节](/deep-learning/math-foundation/#121-形状点积与余弦相似度)），缩放后的相似度矩阵（logits）为

<span id="eq-3"></span>

$$
\ell_{ij} = s \cdot \mathbf{u}_i^\top \mathbf{v}_j, \qquad s = 1/\tau \tag{3}
$$

损失把每一行和每一列各当作一个 $$B$$ 分类问题做交叉熵（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)）[[2]](#ref-2)：

<span id="eq-4"></span>

$$
\mathcal{L} = \frac{1}{2}\left[\frac{1}{B}\sum_{i=1}^{B} -\log \frac{e^{\ell_{ii}}}{\sum_{j=1}^{B} e^{\ell_{ij}}} \;+\; \frac{1}{B}\sum_{j=1}^{B} -\log \frac{e^{\ell_{jj}}}{\sum_{i=1}^{B} e^{\ell_{ij}}}\right] \tag{4}
$$

第一项是“图找文”：第 $$i$$ 张图要在 $$B$$ 段文字中认出第 $$i$$ 段；第二项是“文找图”。这种损失叫 InfoNCE（或 multi-class N-pair loss）。

```python
class CLIP(nn.Module):
    def __init__(self, image, text, init_temp=0.07):
        super().__init__()
        self.image, self.text = image, text
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / init_temp)))

    def forward(self, imgs, ids):
        u = F.normalize(self.image(imgs), dim=-1)            # (B, E)
        v = F.normalize(self.text(ids), dim=-1)              # (B, E)
        s = self.logit_scale.exp().clamp(max=100)
        return s * u @ v.t()                                 # (B, B)


def clip_loss(logits):
    y = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y)) / 2
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **`self.logit_scale`**：存储对数尺度的温度倒数 $$t = \log(1/\tau)$$（`init_temp=0.07` 对应初始 $$t \approx 2.659$$、$$s = e^t \approx 14.3$$），保证优化过程中取指数后 $$s$$ 恒大于 0。
- **`F.normalize(..., dim=-1)`**：沿嵌入维 $$E$$ 做 $$L_2$$ 归一化，使 $$\lVert\mathbf{u}_i\rVert_2 = \lVert\mathbf{v}_j\rVert_2 = 1$$；这样矩阵乘 `u @ v.t()` 的第 $$(i, j)$$ 项恰好是余弦相似度 $$\mathbf{u}_i^\top \mathbf{v}_j \in [-1, 1]$$。
- **`s = self.logit_scale.exp().clamp(max=100)`**：还原缩放因子 $$s = 1/\tau$$ 并按 CLIP 论文截断到上限 100（对应 $$\tau \ge 0.01$$），防止 logits 过尖导致梯度爆炸；最终返回 `(B, B)` 的相似度 logits 矩阵，对应式 [(3)](#eq-3)。
- **`y = torch.arange(len(logits), device=logits.device)`**：构造对角线标签 `[0, 1, ..., B-1]`——第 $$i$$ 行的正样本在第 $$i$$ 列，第 $$j$$ 列的正样本在第 $$j$$ 行。
- **`(F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y)) / 2`**：`F.cross_entropy` 对每行做 log-softmax 后取目标位置负对数概率求平均；第一项是图找文（按行），对 `logits.t()` 做同样的交叉熵就是文找图（按列），两者平均严格对应式 [(4)](#eq-4)。

</details>

| 公式 | 代码 |
|---|---|
| $$\mathbf{u}_i = f_{\text{img}}(x_i) / \lVert f_{\text{img}}(x_i) \rVert$$ | `F.normalize(self.image(imgs), dim=-1)` |
| $$s = 1/\tau = e^{\text{logit\_scale}}$$，上限 100 | `self.logit_scale.exp().clamp(max=100)` |
| $$\ell_{ij} = s\, \mathbf{u}_i^\top \mathbf{v}_j$$ | `s * u @ v.t()` |
| 行方向交叉熵（图找文） | `F.cross_entropy(logits, y)` |
| 列方向交叉熵（文找图） | `F.cross_entropy(logits.t(), y)` |

**温度为什么要学、为什么要设上限。** 归一化之后点积只在 $$[-1, 1]$$ 之间。如果 $$s = 1$$，logit 的差别最多是 2，softmax 几乎是均匀分布，损失下不去（本节末尾手算一遍的例子里，损失是 0.95 而不是 0.08）。$$s$$ 越大，softmax 越“尖”，模型越关注最难区分的负样本。CLIP 把 $$\log s$$ 作为可学习参数，初始 $$\tau = 0.07$$（$$s \approx 14.3$$），训练中 $$s$$ 会一路增大；为了防止训练不稳定，$$s$$ 被限制在 100 以内 [[2]](#ref-2)。官方的 CLIP 模型训练结束时 $$s$$ 都到了 100。参数化成 $$\log s$$ 而不是 $$s$$，保证了 $$s$$ 始终为正，并且乘性的变化在对数空间里是加性的，更容易优化。

<details class="callout" markdown="1">
<summary markdown="span">深入一问：可学习温度 $$\tau$$（$$s = e^t = 1/\tau$$）怎样控制 logits 尖锐度与难负样本的梯度权重？</summary>

记第 $$i$$ 张图与第 $$j$$ 段文字的余弦相似度为 $$c_{ij} = \mathbf{u}_i^\top \mathbf{v}_j \in [-1, 1]$$，缩放后的 logit 为 $$\ell_{ij} = s\,c_{ij} = e^t c_{ij}$$，行方向 softmax 概率为 $$p_{ij} = \frac{e^{s c_{ij}}}{\sum_{k=1}^{B} e^{s c_{ik}}}$$。考察式 [(4)](#eq-4) 中第 $$i$$ 行的损失 $$\mathcal{L}_i = -\log p_{ii} = -s c_{ii} + \log \sum_{k=1}^{B} e^{s c_{ik}}$$，对 $$c_{ij}$$ 和图像向量 $$\mathbf{u}_i$$ 求偏导：

$$
\begin{aligned}
\frac{\partial \mathcal{L}_i}{\partial c_{ii}} &= -s\,(1 - p_{ii}) = -s \sum_{j \ne i} p_{ij}, \\
\frac{\partial \mathcal{L}_i}{\partial c_{ij}} &= s\,p_{ij} \qquad (j \ne i), \\
\frac{\partial \mathcal{L}_i}{\partial \mathbf{u}_i} &= s \sum_{j \ne i} p_{ij}\,(\mathbf{v}_j - \mathbf{v}_i).
\end{aligned}
$$

（文找图的列方向梯度完全对称，只需交换 $$\mathbf{u}$$ 与 $$\mathbf{v}$$。）由此直接看出温度 $$s = 1/\tau$$ 对梯度的两个核心作用：

- **自动调节难负样本的相对权重**：任意两个负样本 $$j_1, j_2 \ne i$$ 的梯度大小之比为

  $$
  \frac{\lvert \partial \mathcal{L}_i / \partial c_{i j_1} \rvert}{\lvert \partial \mathcal{L}_i / \partial c_{i j_2} \rvert} = \frac{p_{i j_1}}{p_{i j_2}} = \exp\!\big(s\,(c_{i j_1} - c_{i j_2})\big).
  $$

  当 $$s$$ 较小（$$\tau$$ 较大）时，$$\exp(s(c_{i j_1} - c_{i j_2})) \approx 1$$，所有负样本几乎平分梯度，模型把大量更新浪费在本来就毫不相关的“简单负样本”上；当 $$s$$ 增大（$$\tau$$ 减小）时，指数项急剧放大相似度差值，权重 $$p_{ij}$$ 高度集中到与 $$\mathbf{u}_i$$ 最相似的少数**难负样本**（hard negatives）上，梯度近似只把 $$\mathbf{u}_i$$ 推离最难区分的 $$\mathbf{v}_j$$、拉向正样本 $$\mathbf{v}_i$$。
- **为什么要参数化为 $$t = \log s$$ 并截断 $$s \le 100$$**：一是 $$s = e^t$$ 自动保证正值，且对 $$t$$ 的梯度 $$\frac{\partial \mathcal{L}_i}{\partial t} = s\left(\sum_{j=1}^B p_{ij} c_{ij} - c_{ii}\right)$$ 天然带有一个与 $$s$$ 成比例的步长缩放；二是随着 $$s$$ 变大，梯度幅值被整体放大 $$s$$ 倍，一旦 batch 中出现噪声配对或语义相近的“假负样本”，单对样本就会产生极大的尖锐梯度（$$s \to \infty$$ 时 log-sum-exp 退化为不可微的硬 $$\max$$），导致训练振荡发散。把 $$s$$ 截断在 100（$$\tau \ge 0.01$$）正是在“足够聚焦难负样本”与“数值稳定”之间的工程折中。

</details>

**batch 大小为什么重要。** 每张图的负样本数是 $$B-1$$。负样本越多，任务越难，学到的表示越细。CLIP 用了 $$B = 32768$$：相似度矩阵有 10 亿个元素，需要把各个 GPU 上的向量收集到一起（all-gather）再算。这是 CLIP 训练代价高的主要原因之一，也是 SigLIP 要解决的问题（[第 7 节](#7-后续发展)）。

> **易错点：batch 内的“假负样本”。** 损失假设一个 batch 里只有对角线是配对的。但如果 batch 里有两张都是“一只狗”的图，配文也差不多，它们之间也会被当作负样本推开。网络数据规模大、内容杂，这种情况比例不高；在类别很少的数据上（比如[第 5.3 节](#53-一个迷你-clip)的 FashionMNIST 只有 10 类），一个 batch 里大量样本是同类的，损失有一个明显的下限，[第 5.3 节](#53-一个迷你-clip)会算出这个下限。

#### 最小版本

CLIP 的损失可以用几行代码算出来；下面用一个 $$3 \times 3$$ 的相似度矩阵（数字和后面的手算一遍相同）算对称对比损失：

```python
sim = torch.tensor([[0.30, 0.10, 0.05],
                    [0.12, 0.25, 0.08],
                    [0.02, 0.06, 0.28]])                 # 归一化向量的点积
logits = sim / 0.07                                      # 乘以 1/tau
y = torch.arange(3)                                      # 第 i 张图配第 i 段文字
loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y)) / 2
print(logits.softmax(1)[0].round(decimals=2), round(loss.item(), 3))
# tensor([0.9200, 0.0500, 0.0300]) 0.119
```

#### 手算一遍：三对图文的相似度矩阵

**CLIP 的相似度矩阵：** 假设一个 batch 有 $$B = 3$$ 对图文，归一化后的图像向量和文本向量两两做点积（余弦相似度）为

$$
\begin{bmatrix} 0.30 & 0.10 & 0.05 \\ 0.12 & 0.25 & 0.08 \\ 0.02 & 0.06 & 0.28 \end{bmatrix}
$$

第 $$i$$ 行第 $$j$$ 列是第 $$i$$ 张图和第 $$j$$ 段文字的相似度，对角线是配对的。余弦相似度只在 $$[-1, 1]$$ 之间，差别很小，直接做 softmax 几乎是均匀分布；CLIP 把它乘以 $$1/\tau$$（初始 $$\tau = 0.07$$，即乘以约 14.3）再做 softmax。第一行变成 $$[4.29, 1.43, 0.71]$$，softmax 后对角线的概率是 0.92，这一行的交叉熵损失是 $$-\log 0.92 = 0.08$$。如果不乘 $$1/\tau$$，概率只有 0.39，损失为 0.95。温度决定了损失对相似度差别有多敏感，这也是 CLIP 把 $$\log(1/\tau)$$ 设为可学习参数的原因。

### 4.5 参数量验证

| 模型 | 图像编码器 | 文本编码器 | $$E$$ | 本文实现：总计 / 图像 / 文本 |
|---|---|---|---|---|
| ViT-B/32 | $$L=12, D=768, p=32$$ | $$L=12, D=512$$，8 头 | 512 | 151.3M / 87.8M / 63.4M |
| ViT-B/16 | $$L=12, D=768, p=16$$ | 同上 | 512 | 149.6M / 86.2M / 63.4M |
| ViT-L/14 | $$L=24, D=1024, p=14$$ | $$L=12, D=768$$，12 头 | 768 | 427.6M / 304.0M / 123.7M |
| ViT-L/14@336 | 同上，输入 336 | 同上 | 768 | 427.9M / 304.3M / 123.7M |

这与官方 `openai/CLIP` 发布的模型参数量一致（ViT-B/32 约 151.3M，ViT-L/14 约 427.6M）。其中 ViT-L/14 的文本编码器约 1.2 亿参数，就是 SD 1.x 里冻结使用的那个文本编码器。另外一个检查：随机初始化时所有 logit 几乎相等，损失应该约等于 $$\log B$$；$$B = 256$$ 时实测 5.545，$$\log 256 = 5.545$$。

### 4.6 零样本分类和提示工程

零样本分类就是把类别名变成文本向量，用它们当分类器的权重：

```python
@torch.no_grad()
def zero_shot_classifier(model, classnames, templates):
    W = []
    for c in classnames:
        texts = [t.format(c) for t in templates]           # 例如 "a photo of a {}."
        v = F.normalize(model.text(tokenize(texts)), dim=-1)
        W.append(F.normalize(v.mean(0), dim=-1))           # 多个提示的平均（提示集成）
    return torch.stack(W)                                  # (类别数, E)

# 预测：logits = F.normalize(model.image(x), dim=-1) @ W.t()，取 argmax
```

CLIP 论文发现提示的写法影响很大 [[2]](#ref-2)：

- **只用类别名效果差**，因为训练时的文字很少是单个词，而且一词多义（“crane” 可以是鹤也可以是起重机）。用 “A photo of a {label}.” 这样的模板，ImageNet 准确率就提高 1.3%。
- **针对数据集加上下文**：例如宠物数据集用 “A photo of a {label}, a type of pet.”。
- **提示集成**：对同一个类别用多个模板（ImageNet 用了 80 个，如 “a bad photo of a {}.”、“a sculpture of a {}.”），把文本向量平均后再归一化。在 ImageNet 上比单个默认提示再提高 3.5%。提示工程和集成合起来提高近 5%。

集成在向量空间里做（平均文本向量），而不是在概率上做，所以推理时的代价和单个提示一样：每个类别只有一个向量。

**零样本和线性探针。** 另一种评估方式是冻结图像编码器，用标注数据在它的输出上训练一个线性分类器（linear probe）。CLIP 论文发现，零样本 CLIP 的效果大约相当于每类用 4 个样本训练的线性探针；有足够多的标注数据时，线性探针更好。[第 5.3 节](#53-一个迷你-clip)的迷你 CLIP 同时报告这两个数。

## 5. 实验：FashionMNIST

三个小实验，都在 4 核 CPU 上运行，代码在 `code/vitclip/`。

### 5.1 ViT 和 CNN：数据量的影响

同样的训练设置下，比较一个小 CNN 和一个小 ViT 在不同训练数据量下的测试准确率（`exp_data_size.py`）：

- **CNN**：两个 $$3 \times 3$$ 卷积层（32、64 通道，各接 2 倍池化）加两层全连接，42 万参数，每张图约 400 万次乘加。
- **ViT**：$$p = 4$$（$$7 \times 7 = 49$$ 个 patch token 加 [CLS]），$$D = 64$$，$$L = 6$$，4 个头，31 万参数，每张图约 1500 万次乘加。
- **训练**：从 6 万张训练图中随机取 1k、6k、60k 张，两个模型都训练 2000 步，batch 128，AdamW（学习率 $$10^{-3}$$，权重衰减 0.05，100 步 warmup 后余弦衰减，见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)），数据增强为随机平移 2 像素和水平翻转。在完整的 1 万张测试集上评估。

![数据量和准确率](/deep-learning/assets/vit-clip/data_size.png)

| 训练图像数 | CNN 训练 / 测试准确率 | ViT 训练 / 测试准确率 | 差距（测试） |
|---|---|---|---|
| 1k | 99.2% / 83.9% | 90.7% / 79.1% | 4.8 |
| 6k | 92.2% / 87.9% | 84.2% / 82.7% | 5.2 |
| 60k | 89.8% / 89.1% | 83.6% / 83.5% | 5.5 |

（训练准确率在训练子集的前 5000 张上测，不加数据增强。）

**结果：在所有数据量下 CNN 都更好，差距也没有随数据量缩小（约 5 个百分点）。** 这个实验没有复现 ViT 论文里“数据多了 ViT 追上并超过 CNN”的趋势，原因也很清楚：

- **60k 张图离 ViT 的优势区间还差几个数量级。** ViT 论文里两者相当是在 ImageNet-21k（1400 万张）上，ViT 超过 ResNet 是在 JFT-300M（3 亿张）上。1k 到 60k 全部属于“数据少”的区间，在这个区间里卷积先验一直有用。
- **ViT 不仅泛化差，而且没有训练充分。** 1k 张时，CNN 的训练准确率已经到 99.2%（几乎背下了训练集），测试仍有 83.9%；ViT 训练准确率只有 90.7%。6k、60k 时 ViT 的训练准确率（84%）也明显低于 CNN（90%–92%）。也就是说，同样 2000 步，ViT 连训练集都拟合得更慢：没有局部性先验，它需要先从数据中学会“相邻像素相关”，这本身就要花训练量。这和 [DiT 第 8.1 节](/deep-learning/dit/#81-dit-和-u-net)看到的现象一样：Transformer 起步慢，需要更多的训练。
- **ViT 每步更贵。** 在 CPU 上 ViT 每次运行约 250 秒，CNN 约 50 秒。

所以这个实验能说明的是“数据少、训练短时 CNN 的先验是实打实的优势”，而不是 ViT 论文的主结论。要在 CPU 规模上看到 ViT 追上 CNN 是做不到的；论文的结论需要千万张以上的预训练数据。

### 5.2 位置编码学到了什么

取[第 5.1 节](#51-vit-和-cnn数据量的影响)在 60k 张图上训练的 ViT，计算 49 个 patch 位置编码两两之间的余弦相似度（见[数学基础第 12.1 节](/deep-learning/math-foundation/#121-形状点积与余弦相似度)）。下图第 $$r$$ 行第 $$c$$ 列的小图，画的是位置 $$(r, c)$$ 的编码和所有 49 个位置的相似度（亮表示相似）：

![位置编码的相似度](/deep-learning/assets/vit-clip/pos_embed_sim.png)

位置编码是随机初始化、按一维序列加上去的，模型并不知道“第 8 个 token 在第 1 个 token 的正下方”。但训练之后，按二维位置分组统计相似度的平均值：

| 两个位置的关系 | 平均余弦相似度 |
|---|---|
| 上下或左右相邻 | 0.51 |
| 同一行、左右镜像（第 $$c$$ 列和第 $$6-c$$ 列） | 0.59 |
| 同一行（其他） | 0.21 |
| 同一列（其他） | 0.25 |
| 不同行也不同列 | −0.08 |

- **学到了二维结构。** 相邻位置的编码最相似，同一行、同一列次之，其余位置接近正交。这和 ViT 论文附录的可视化一致 [[1]](#ref-1)：一维可学习编码自己学出了行列结构，这也是一维和二维编码效果差不多的原因。
- **学到了左右对称。** 镜像位置的相似度甚至高于相邻位置。这来自训练时的**水平翻转**数据增强：翻转后，第 $$c$$ 列的内容出现在第 $$6-c$$ 列，对分类来说这两个位置可以互换，模型就让它们的编码变得相似。位置编码学到的不只是几何位置，还包括数据（和数据增强）里的对称性。

### 5.3 一个迷你 CLIP

真正的 CLIP 需要上亿对图文，这里用 FashionMNIST 加**合成的描述**做一个能在 CPU 上几分钟训练完的版本（`exp_clip.py`），目的是把[第 4 节](#4-clip)的每个部件真正跑一遍。

**数据。** 每张训练图每次被采样时，随机生成一句描述：

- 从 6 个模板中随机选一个：“a photo of a {}”、“a picture of a {}”、“an image of a {}”、“a {}”、“this is a {}”、“a product photo of a {}”；
- 类别名从同义词中随机选，比如 trousers / pants / jeans，sneaker / trainer / running shoe；
- 一半的描述前面加一个形容词 “dark” 或 “light”：衣物像素的平均亮度低于该类的中位数就是 dark，否则是 light。这让描述包含了类别之外的信息。

例如同一张裤子的图，这一次的描述是 “a picture of a dark jeans”，下一次可能是 “this is a pants”。**训练过程不使用类别标签**，只有图文配对。

**模型。** 图像塔是[第 4.2 节](#42-图像编码器)的 `ImageEncoder`（$$p = 4$$，$$D = 64$$，$$L = 4$$，4 个头）；文本塔是[第 4.3 节](#43-文本编码器)的 `TextEncoder`（词级分词器，44 个词，最长 12 个 token，$$D = 64$$，$$L = 2$$，带 causal mask，`[EOT]` 放在词表最后）；共享空间 $$E = 64$$，共 32 万参数。batch 256，训练 1500 步，AdamW（学习率 $$10^{-3}$$，余弦衰减），初始 $$\tau = 0.07$$。4 核 CPU 上约 4 分钟。

**训练曲线和温度：**

![训练损失和温度](/deep-learning/assets/vit-clip/clip_curves.png)

**零样本分类**（1 万张测试图，不使用任何标注训练分类器）：

| 方法 | 测试准确率 |
|---|---|
| 单个提示 “a photo of a {类别名}” | 88.7% |
| 提示集成（6 个模板 × 每类所有同义词，平均文本向量） | 88.6% |
| 训练中没出现过的模板 “a photo of the {类别名}” | 88.5% |
| 线性探针（冻结图像塔，用 1 万张有标注的训练图训练线性分类器） | 88.7% |

每类一张测试图，对 10 个类别提示的 softmax 概率：

![零样本分类的概率矩阵](/deep-learning/assets/vit-clip/clip_zeroshot_matrix.png)

**文本检索图像**（对 1 万张测试图按相似度排序，每行取前 8 张）：

![文本检索图像](/deep-learning/assets/vit-clip/clip_retrieval.png)

结果和分析：

- **只靠图文配对就学会了分类。** 零样本准确率 88.7%，和用标注训练的线性探针（88.7%）几乎一样，也接近[第 5.1 节](#51-vit-和-cnn数据量的影响)有监督训练的 CNN（60k 张图，89.1%）。CLIP 论文中零样本效果相当于每类 4 个样本的线性探针，这里两者持平，是因为这个任务里描述携带的类别信息和标签完全一样，而真实的网络图文噪声大得多。混淆主要出现在 shirt、t-shirt、pullover、coat 之间（shirt 只有 63% 被分对，14% 被分成 t-shirt），三种鞋之间也有少量混淆，这和有监督分类器在 FashionMNIST 上的常见错误一致。
- **学到了类别之外的属性。** 在每个类别内用 “a photo of a dark X” 和 “a photo of a light X” 二选一，判断图像属于较暗还是较亮的一半，平均准确率 94.4%（凉鞋和运动鞋最低，约 88%–90%，它们的像素少，亮度估计更不稳定）。检索结果中 “dark bag” 和 “light bag” 返回的图明显不同。这是用文字监督相对于类别标签的好处：描述里有什么，模型就学什么。
- **提示集成在这里没有提升。** 训练用的模板和同义词本身就很少，每个提示得到的类别向量已经几乎一样，平均之后没有新信息。真实 CLIP 的提示集成有效，是因为训练文本的写法千变万化，单个提示的向量带有偶然的偏差，平均能抵消掉。没见过的模板 “a photo of the ...” 准确率几乎不变，说明文本塔没有死记整句话，主要依赖类别词。
- **损失停在约 3.2，远高于 0。** 这就是[第 4.4 节](#44-对称对比损失和可学习温度)说的“假负样本”：10 个类别、batch 256，每张图在 batch 里平均有 $$k = 26.5$$ 张同类图（含自己）。同类图的描述只有模板、同义词和亮度词的区别，而模板和同义词不携带任何图像信息，模型不可能分辨“这句 a picture of a pants 配的是这 26 张裤子图里的哪一张”。假设模型能完美分辨类别和亮度、其余都无法分辨，可以估算损失下限：图找文时约有 $$0.75k$$ 段描述同样合适（一半不带形容词的描述，加上四分之一带对了形容词的），文找图时不带形容词的描述对应 $$k$$ 张图、带形容词的对应 $$k/2$$ 张，下限约为 $$\tfrac{1}{2}\log(0.75k) + \tfrac{1}{4}[\log k + \log(k/2)] \approx 2.96$$。实际的 3.2 离这个下限不远。
- **温度几乎没有变化**（$$1/\tau$$ 从 14.3 变到 14.9），而真实 CLIP 的 $$1/\tau$$ 会一路升到 100。原因同上：同类样本无法区分时，再把 softmax 变尖也降不了损失，反而会让同类之间的错误更“自信”，所以温度停在中间。真实数据里几乎每段描述都是唯一的，正确配对可以和所有负样本区分开，把 $$1/\tau$$ 调大才能继续降低损失。这个对比说明，温度学到多大，取决于数据中正负样本能被区分到什么程度。

> **易错点：不要对 logit_scale 做权重衰减。** 和 OpenCLIP 一样，本实验的 `logit_scale`、偏置和 LayerNorm 参数不加权重衰减。如果对所有参数加 0.05 的权重衰减，`logit_scale` 会被往 0 拉（$$1/\tau$$ 被往 1 拉），在这个实验里最终 $$1/\tau$$ 为 14.0（不加衰减时是 14.9），零样本准确率差别不大（88.6% 对 88.7%）。在真实规模的训练中，温度需要一路升到 100，对它做衰减的影响会大得多。

### 5.4 这组实验能说明什么、不能说明什么

| 实验 | 能说明 | 不能说明 |
|---|---|---|
| ViT 和 CNN 的数据量对比 | 数据少、训练短时，卷积先验有实打实的优势；ViT 连训练集都拟合得更慢 | ViT 在大数据上超过 CNN。这需要千万到上亿张图，CPU 规模做不到 |
| 位置编码可视化 | 一维可学习编码能自己学出二维结构，还会学到数据增强带来的对称性 | 一维和二维编码哪个更好（需要在更大的数据上做消融） |
| 迷你 CLIP | 对称对比损失、双塔、[EOT] 取特征、提示分类都能正常工作；文字监督能学到类别之外的属性；batch 内同类样本造成损失下限，并让温度停在中间 | 真实 CLIP 的零样本能力和鲁棒性。那来自 4 亿对多样的图文，这里的描述是用 10 个类别合成的，“零样本”的类别名在训练描述里出现过 |

最后一点值得强调：这里的“零样本”是指**没有训练分类器、没有使用标签**，而不是“没见过这个类别”。真实 CLIP 的零样本也是同样的意思：ImageNet 的类别名在网络文本里大多出现过，CLIP 的能力来自训练数据覆盖了足够多的概念。

## 6. 自监督视觉表征：MAE 与 DINO

ViT 用类别标签训练，CLIP 用配对的文字训练。本节介绍第三种监督来源：只用图像本身。本站的评测指标、三维生成、多模态等文章经常用到 DINOv2 的特征，这里说明它和 MAE 学到的是什么、为什么好用。

### 6.1 为什么要自监督

前面两种监督各有代价：

- **类别标签**：标注贵，而且特征被 1000 个类别“塑形”：只要能区分这些类别，别的信息（物体的部件、形状、位置）可以丢掉（[第 1.2.1 节](#121-有监督分类的局限)）。
- **配对文字**：CLIP 需要数亿对图文。文字通常只描述画面里最显眼、能叫出名字的东西，“左边第三个窗户的形状”“桌面离镜头多远”很少写进配文。所以 CLIP 的特征偏语义，计数、距离、细粒度空间关系较弱（[第 1.2.4 节](#124-clip-的局限)）。

**自监督**（self-supervised）只用没有任何标注的图像，从图像本身构造训练目标。按目标的形式，视觉自监督大致分两类：

1. **掩码图像建模**（masked image modeling，MIM）：遮住图像的一部分，让模型根据剩下的部分把它补出来。这是 BERT 的“完形填空”在图像上的版本。代表是 MAE（[第 6.2 节](#62-mae遮住大部分-patch-再重建)）。
2. **联合嵌入**（joint embedding）：对同一张图做两次不同的随机增强（裁剪、颜色抖动、模糊等），要求两个视图的表示一致。模型要学会忽略增强带来的变化，只保留“这是同一个东西”的信息，也就是学到对增强的**不变性**。代表是 DINO（[第 6.3 节](#63-dino没有标签的自蒸馏)）。

联合嵌入有一个绕不开的问题：**坍缩**（collapse）。如果只要求两个视图的输出相同，模型把所有图像都映射成同一个常数向量就能让损失为 0，什么也没学到。各种方法的区别主要在于怎样防止坍缩：

- **对比学习**：SimCLR [[11]](#ref-11) 和 MoCo [[12]](#ref-12) 把同一张图的另一个视图当正样本、其他图像当负样本，用的就是[第 4.4 节](#44-对称对比损失和可学习温度)的 InfoNCE 损失，只是两边都是同一个图像编码器，正样本由数据增强产生，不需要文字。负样本把不同图像的表示推开，常数解的损失很高。SimCLR 的负样本来自同一个 batch（需要 4096 这样的大 batch）；MoCo 用一个队列存放之前 batch 的特征当负样本，并让产生这些特征的编码器是主编码器参数的滑动平均（momentum encoder），保证队列里的特征变化缓慢、彼此可比。
- **自蒸馏**：BYOL（2020）发现不用负样本也能训练：一个网络去预测另一个“慢速”网络（参数是它的滑动平均）的输出，加上一些不对称设计就不会坍缩。DINO 沿这条路线走下去，用输出分布的居中和锐化防止坍缩（[第 6.3.3 节](#633-为什么不会坍缩居中和锐化)）。
- 掩码图像建模的目标是像素（或别的固定目标），不存在常数解，没有坍缩问题。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="MAE 和 DINO 的训练流程对比">
  <defs><marker id="ah6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <text x="20" y="24">MAE：遮住大部分 patch，再重建像素</text>
  <rect x="20" y="40" width="120" height="56" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="80" y="63" text-anchor="middle">196 个 patch</text><text x="80" y="82" text-anchor="middle" class="sm">随机遮住 75%</text>
  <line x1="140" y1="68" x2="161" y2="68" stroke="#667085" marker-end="url(#ah6)"/>
  <rect x="165" y="40" width="140" height="56" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="235" y="63" text-anchor="middle">编码器（ViT）</text><text x="235" y="82" text-anchor="middle" class="sm">只看 49 个可见 patch</text>
  <line x1="305" y1="68" x2="326" y2="68" stroke="#667085" marker-end="url(#ah6)"/>
  <rect x="330" y="40" width="140" height="56" rx="8" fill="#efe8f6" stroke="#6a4c93"/>
  <text x="400" y="63" text-anchor="middle">补上 mask token</text><text x="400" y="82" text-anchor="middle" class="sm">按 ids_restore 还原顺序</text>
  <line x1="470" y1="68" x2="491" y2="68" stroke="#667085" marker-end="url(#ah6)"/>
  <rect x="495" y="40" width="115" height="56" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="552" y="63" text-anchor="middle">轻量解码器</text><text x="552" y="82" text-anchor="middle" class="sm">8 层，宽 512</text>
  <line x1="610" y1="68" x2="631" y2="68" stroke="#667085" marker-end="url(#ah6)"/>
  <rect x="635" y="40" width="115" height="56" rx="8" fill="#f8ece0" stroke="#b5651d"/>
  <text x="692" y="63" text-anchor="middle">重建像素</text><text x="692" y="82" text-anchor="middle" class="sm">只在被遮处算 MSE</text>
  <line x1="20" y1="124" x2="750" y2="124" stroke="#d0d5dd" stroke-dasharray="4 4"/>
  <text x="20" y="150">DINO：学生网络去匹配教师网络的输出分布</text>
  <rect x="20" y="178" width="135" height="96" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="87" y="204" text-anchor="middle">同一张图</text>
  <text x="87" y="226" text-anchor="middle" class="sm">2 个全局裁剪 224²</text>
  <text x="87" y="246" text-anchor="middle" class="sm">6–10 个局部裁剪 96²</text>
  <line x1="155" y1="205" x2="181" y2="191" stroke="#667085" marker-end="url(#ah6)"/>
  <line x1="155" y1="248" x2="181" y2="258" stroke="#667085" marker-end="url(#ah6)"/>
  <rect x="185" y="165" width="180" height="46" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="275" y="184" text-anchor="middle">学生网络 θs</text><text x="275" y="202" text-anchor="middle" class="sm">看全部裁剪，softmax(·/τs)</text>
  <rect x="185" y="237" width="180" height="46" rx="8" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="275" y="256" text-anchor="middle">教师网络 θt</text><text x="275" y="274" text-anchor="middle" class="sm">只看全局裁剪，停梯度</text>
  <line x1="240" y1="211" x2="240" y2="233" stroke="#3f7a4f" stroke-dasharray="3 2" marker-end="url(#ah6)"/>
  <text x="248" y="228" class="sm">EMA</text>
  <line x1="365" y1="260" x2="391" y2="260" stroke="#667085" marker-end="url(#ah6)"/>
  <rect x="395" y="237" width="150" height="46" rx="8" fill="#efe8f6" stroke="#6a4c93"/>
  <text x="470" y="256" text-anchor="middle">居中（减 c）+ 锐化</text><text x="470" y="274" text-anchor="middle" class="sm">softmax(·/τt)，τt ≪ τs</text>
  <line x1="365" y1="188" x2="581" y2="213" stroke="#667085" marker-end="url(#ah6)"/>
  <line x1="545" y1="252" x2="581" y2="236" stroke="#667085" marker-end="url(#ah6)"/>
  <rect x="585" y="196" width="165" height="56" rx="8" fill="#f8ece0" stroke="#b5651d"/>
  <text x="667" y="219" text-anchor="middle">交叉熵 H(Pt, Ps)</text><text x="667" y="238" text-anchor="middle" class="sm">不同视图两两配对</text>
</svg>
<figcaption>MAE 和 DINO 的训练流程。上：MAE 的编码器只处理可见的 25% patch，解码器补上 mask token 后重建被遮住的像素。下：DINO 把同一张图的多个裁剪分别送进学生和教师网络，教师只看全局裁剪、参数是学生的滑动平均（EMA），学生的输出分布要和教师在另一个视图上的分布一致。</figcaption>
</figure>

### 6.2 MAE：遮住大部分 patch 再重建

#### 6.2.1 做法

MAE（Masked Autoencoder，He 等，2022）[[7]](#ref-7) 的结构是一个不对称的编码器–解码器：

1. **随机遮挡**：图像切成 $$N$$ 个 patch（ViT-B/16 在 224 输入下 $$N = 196$$），均匀随机地遮住其中比例为 $$r = 75\%$$ 的 patch，只留下 $$N(1-r) = 49$$ 个。
2. **编码器只看可见 patch**：编码器是一个普通 ViT（[第 3 节](#3-vit)），输入只有可见的 49 个 patch token（加上各自的位置编码），**不放任何 mask token**。
3. **解码器补全**：编码器的输出线性映射到解码器的宽度，在被遮住的位置插入同一个可学习的 mask token，按原来的顺序排好、再加一次位置编码，送进一个轻量的 Transformer 解码器（默认 8 层、宽 512，每个 token 的计算量不到编码器的 10%），最后一个线性层把每个 token 映射成 $$p^2 C$$ 个像素值。
4. **只在被遮住的 patch 上算损失**：

<span id="eq-5"></span>

$$
\mathcal{L}_{\text{MAE}} = \frac{1}{\lvert \mathcal{M} \rvert} \sum_{i \in \mathcal{M}} \frac{1}{p^2 C} \big\lVert \hat{\mathbf{x}}_i - \tilde{\mathbf{x}}_i \big\rVert_2^2, \qquad \tilde{\mathbf{x}}_i = \frac{\mathbf{x}_p^i - \mu_i}{\sqrt{\sigma_i^2 + \epsilon}} \tag{5}
$$

其中 $$\mathcal{M}$$ 是被遮住的 patch 的下标集合，$$\lvert \mathcal{M} \rvert = rN$$；$$\mathbf{x}_p^i \in \mathbb{R}^{p^2 C}$$ 是第 $$i$$ 个 patch 展平后的像素（和式 [(1)](#eq-1) 相同）；$$\mu_i, \sigma_i^2$$ 是这个 patch 内 $$p^2 C$$ 个像素的均值和方差，$$\epsilon = 10^{-6}$$ 防止除零；$$\tilde{\mathbf{x}}_i$$ 是归一化后的目标；$$\hat{\mathbf{x}}_i$$ 是解码器在这个位置的输出。论文发现用逐 patch 归一化的像素做目标，比直接用原始像素学到的表示更好：去掉每块的亮度和对比度后，模型更关注局部的结构和纹理。

可见的 patch 不算损失，因为把输入抄到输出没有任何难度。训练结束后**解码器被丢掉**，只留下编码器；下游任务时编码器看到的是完整的、没有遮挡的图像。

#### 6.2.2 为什么遮 75% 这么多

BERT 只遮 15% 的词，MAE 却要遮 75%。原因在于两种数据的信息密度不同 [[7]](#ref-7)：

- **语言信息密度高**：每个词都携带很多语义，遮掉 15% 已经要求模型理解句子。
- **图像空间冗余大**：相邻 patch 高度相关，只遮一小部分时，模型从周围 patch 插值就能补得很好，不需要理解画面里是什么。遮到 75%，大部分区域都看不到，只能靠“这是一只狗的头，那么耳朵大概在这里”这样的整体理解去补。

论文的消融里，75% 左右的遮挡比例对微调和线性探针（[第 4.6 节](#46-零样本分类和提示工程)末尾）都是最好的；遮挡方式用均匀随机比按块遮挡、按网格遮挡更好。

高遮挡比例还有一个直接的好处：**编码器只处理 25% 的 token**。线性层的计算量降到 1/4，注意力降到约 1/16；解码器很轻，整体训练加速 3 倍以上 [[7]](#ref-7)。编码器不处理 mask token 还避免了训练和使用时的差异：下游任务里没有 mask token，编码器从头到尾只见过真实的 patch。

#### 6.2.3 MAE 的特征适合微调，不适合直接用

MAE 预训练的 ViT-H 只用 ImageNet-1k 的图像（不用标签）预训练、再在 ImageNet-1k 上微调，达到 87.8% 的 top-1，是当时只用 ImageNet-1k 数据的方法里最好的 [[7]](#ref-7)；在检测、分割上微调也优于有监督预训练。SAM 的图像编码器就是 MAE 预训练的 ViT-H。

但 MAE 的**冻结特征**并不强：线性探针明显低于微调，论文的 ViT-L 消融里两者相差十个百分点以上。原因是重建像素的目标要求特征保留大量低层信息（颜色、纹理、精确位置），语义信息是以非线性的方式编码在里面的，一个线性分类器取不出来；微调时整个网络一起更新，才能把这些信息重新组织好。所以 MAE 主要被当作**初始化**使用，而 DINO / DINOv2 被当作**现成的特征提取器**使用。

#### 6.2.4 最小版本：随机遮挡和还原顺序

MAE 官方实现用两次 `argsort` 完成遮挡：给每个 patch 一个随机分数，排序后取分数最小的 25% 作为可见 patch；对排序下标再做一次 `argsort` 得到逆排列 `ids_restore`，解码器用它把“可见 token + mask token”还原成原来的 patch 顺序。

```python
import torch

def random_masking(x, mask_ratio=0.75):                   # x: (B, N, D)
    B, N, D = x.shape
    n_keep = int(N * (1 - mask_ratio))
    noise = torch.rand(B, N)                              # 每个 patch 一个随机分数
    ids_shuffle = torch.argsort(noise, dim=1)             # 分数小的排前面，保留
    ids_restore = torch.argsort(ids_shuffle, dim=1)       # 逆排列
    ids_keep = ids_shuffle[:, :n_keep]
    x_vis = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
    mask = torch.ones(B, N)
    mask[:, :n_keep] = 0                                  # 0 = 可见，1 = 被遮
    mask = torch.gather(mask, 1, ids_restore)             # 换回原来的 patch 顺序
    return x_vis, mask, ids_restore

B, N, D = 2, 196, 768
x = torch.randn(B, N, D)
x_vis, mask, ids_restore = random_masking(x)
print(x_vis.shape, mask.shape, mask.sum(1).tolist())

# 解码器一侧：拼上 mask token，再按 ids_restore 还原顺序
y = torch.cat([x_vis, torch.zeros(B, N - x_vis.shape[1], D)], dim=1)
y = torch.gather(y, 1, ids_restore.unsqueeze(-1).expand(-1, -1, D))
assert torch.equal(y[mask == 0], x[mask == 0])            # 可见 token 回到了原位
assert (y[mask == 1] == 0).all()                          # 被遮的位置是 mask token
```

输出：

```
torch.Size([2, 49, 768]) torch.Size([2, 196]) [147.0, 147.0]
```

每张图保留 49 个 token、遮住 147 个。`ids_restore` 是 `ids_shuffle` 的逆排列，所以 `gather(cat(可见, mask), ids_restore)` 把第 $$k$$ 个可见 token 放回它原来的位置；两条 `assert` 检查的就是这一点。损失 [(5)](#eq-5) 写成代码是 `loss = ((pred - target) ** 2).mean(-1)`，再用 `(loss * mask).sum() / mask.sum()` 只在被遮的 patch 上取平均。完整的检查（包括归一化目标和损失）在 `code/vitclip/ssl_checks.py`。

### 6.3 DINO：没有标签的自蒸馏

#### 6.3.1 学生、教师和多裁剪

DINO（self-**di**stillation with **no** labels，Caron 等，2021）[[8]](#ref-8) 有两个结构完全相同的网络：**学生** $$g_{\theta_s}$$ 和**教师** $$g_{\theta_t}$$。每个网络是一个 ViT 主干加一个投影头（3 层 MLP，最后一层输出 $$K = 65536$$ 维），输出可以看作在 $$K$$ 个“伪类别”上的 logits。这些伪类别没有预先定义的含义，是训练中自己形成的。

**多裁剪**（multi-crop）：对每张图生成两种视图：

- **2 个全局视图** $$x_1^g, x_2^g$$：分辨率 $$224^2$$，覆盖原图的大部分（面积 50% 以上）；
- **若干个局部视图**：分辨率 $$96^2$$，只覆盖原图的一小块（面积 50% 以下），常用 6 到 10 个。

所有视图都送进学生，**教师只看两个全局视图**。学生看到一小块局部（比如只有狗的一只耳朵）时，要输出和教师看到整张图时一样的分布，这迫使特征从局部推断整体，学到“局部–整体”的对应。局部视图分辨率低，多加几个的代价不大。

两个网络的输出都经过带温度的 softmax：

<span id="eq-6"></span>

$$
P_s(x) = \mathrm{softmax}\!\left(\frac{g_{\theta_s}(x)}{\tau_s}\right), \qquad P_t(x) = \mathrm{softmax}\!\left(\frac{g_{\theta_t}(x) - \mathbf{c}}{\tau_t}\right) \tag{6}
$$

其中 $$P_s, P_t \in \mathbb{R}^K$$ 是学生和教师在 $$K$$ 个伪类别上的分布；$$\tau_s = 0.1$$ 是学生的温度；$$\tau_t$$ 是教师的温度，前 30 个 epoch 从 0.04 线性升到 0.07，始终比 $$\tau_s$$ 小；$$\mathbf{c} \in \mathbb{R}^K$$ 是**中心**，下面会讲。温度的作用和 CLIP 的 $$\tau$$（[第 4.4 节](#44-对称对比损失和可学习温度)）一样：$$\tau$$ 越小，分布越尖。

损失是教师分布和学生分布的交叉熵（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)），对所有“教师看全局视图 $$x$$、学生看另一个视图 $$x'$$”的组合求平均 [[8]](#ref-8)：

<span id="eq-7"></span>

$$
\mathcal{L}_{\text{DINO}} = \frac{1}{\lvert \mathcal{P} \rvert} \sum_{(x, x') \in \mathcal{P}} H\big(P_t(x), P_s(x')\big), \qquad H(\mathbf{a}, \mathbf{b}) = -\sum_{k=1}^{K} a_k \log b_k \tag{7}
$$

其中 $$\mathcal{P} = \{(x, x') : x \in \{x_1^g, x_2^g\},\ x' \in V,\ x' \ne x\}$$，$$V$$ 是这张图的全部视图（2 个全局加 $$M$$ 个局部），$$\lvert \mathcal{P} \rvert = 2(M + 1)$$；$$a_k, b_k$$ 是两个分布的第 $$k$$ 个分量。同一个视图不和自己配对。教师的输出不传梯度（stop-gradient），损失只更新学生。

#### 6.3.2 教师是学生的滑动平均

教师没有自己的损失，它的参数是学生参数的**指数滑动平均**（EMA，见[神经网络基础第 3.2.3 节](/deep-learning/nn-basics/#323-ema参数的滑动平均)），中心 $$\mathbf{c}$$ 也是教师输出的滑动平均：

<span id="eq-8"></span>

$$
\theta_t \leftarrow \lambda\, \theta_t + (1 - \lambda)\, \theta_s, \qquad \mathbf{c} \leftarrow m\, \mathbf{c} + (1 - m)\, \frac{1}{B} \sum_{b=1}^{B} g_{\theta_t}(x_b) \tag{8}
$$

其中 $$\lambda$$ 是参数的动量，训练中按余弦从 0.996 升到 1；$$m = 0.9$$ 是中心的动量；求和对一个 batch 里 $$B$$ 张图的教师输出取平均（实现里是对所有全局视图）。

这和 MoCo 的 momentum encoder 是同一个想法 [[12]](#ref-12)。DINO 论文观察到，训练过程中教师始终比学生好：EMA 相当于把学生最近许多步的参数做了集成，噪声更小。于是学生在追一个比自己略好、又变化缓慢的目标，教师又随着学生变好而变好，形成自举。

#### 6.3.3 为什么不会坍缩：居中和锐化

自蒸馏的常数解有两种：

- **一维主导**：所有图像的输出都集中在同一个伪类别上（分布是同一个 one-hot）。
- **均匀分布**：所有图像的输出都是 $$K$$ 个类别上的均匀分布。

DINO 用两个相反的操作互相制衡 [[8]](#ref-8)：

- **居中**（centering）：教师的 logits 减去中心 $$\mathbf{c}$$（式 [(8)](#eq-8)）。某一维对所有图像都偏大时，它会被减掉，所以不会出现一维主导。但只做居中，分布会被推向均匀。
- **锐化**（sharpening）：教师用很低的温度 $$\tau_t$$，让分布变尖。只做锐化，分布会被推向 one-hot，正好是一维主导。

两者同时使用，教师的分布对每张图是尖的（有明确的伪类别），而在一个 batch 上平均之后接近均匀（不同图像落在不同的伪类别上）。论文的消融显示，去掉任何一个都会坍缩。坍缩可以用两个熵来诊断：单张图的分布的熵 $$H(P_t)$$，和 batch 平均分布的熵 $$H(\bar P_t)$$。健康的状态是前者小、后者大；一维主导时两者都接近 0；均匀分布时两者都接近 $$\log K$$。

#### 6.3.4 最小版本：DINO 损失和坍缩诊断

下面是 DINO 官方损失的写法（`chunk` 按视图切开，前 2 个是全局视图），以及一个人为构造的“快要坍缩”的教师输出：每个样本的 logits 在第 0 维上都加了 5。

```python
import math, torch, torch.nn.functional as F

class DINOLoss:
    def __init__(self, K, tau_s=0.1, tau_t=0.04, m=0.9):
        self.center = torch.zeros(1, K)
        self.tau_s, self.tau_t, self.m = tau_s, tau_t, m

    def __call__(self, s_out, t_out, n_crops):           # (n_crops*B, K), (2*B, K)
        s = (s_out / self.tau_s).chunk(n_crops)
        t = F.softmax((t_out - self.center) / self.tau_t, dim=-1).detach().chunk(2)
        total, n = 0.0, 0
        for i, q in enumerate(t):
            for v, sv in enumerate(s):
                if v == i:                                # 同一个视图不配对
                    continue
                total += torch.sum(-q * F.log_softmax(sv, dim=-1), dim=-1).mean()
                n += 1
        self.center = self.m * self.center + (1 - self.m) * t_out.mean(0, keepdim=True)
        return total / n

torch.manual_seed(0)
B, K, n_crops = 8, 4096, 2 + 6
loss_fn = DINOLoss(K)
loss = loss_fn(0.01 * torch.randn(n_crops * B, K), torch.randn(2 * B, K), n_crops)
print(f"{loss.item():.3f} {math.log(K):.3f}")
assert loss.dim() == 0 and loss_fn.center.shape == (1, K)
assert abs(loss.item() - math.log(K)) < 0.05             # 学生输出接近均匀时损失约为 log K

def entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(-1)

g = 0.5 * torch.randn(256, 1024)
g[:, 0] += 5.0                                            # 第 0 维对所有样本都偏大
c = g.mean(0, keepdim=True)                               # 收敛后的中心
for name, logits, tau in [("sharpen only", g, 0.04), ("center only", g - c, 1.0),
                          ("center + sharpen", g - c, 0.04)]:
    P = F.softmax(logits / tau, dim=-1)
    print(f"{name:18s} {entropy(P).mean():.2f} {entropy(P.mean(0)):.2f} "
          f"{P.argmax(-1).unique().numel()}")
```

输出（$$\log 1024 = 6.93$$）：

```
8.334 8.318
sharpen only       0.00 0.00 1
center only        6.81 6.93 225
center + sharpen   0.49 5.74 225
```

- 第一行：学生的输出接近均匀时，交叉熵约等于 $$\log K$$，和 CLIP 随机初始化时损失约为 $$\log B$$（[第 4.5 节](#45-参数量验证)）是同一个检查。2 个教师视图乘以 7 个“另一个视图”，共 14 项。
- **只锐化**：单样本熵和 batch 平均熵都是 0，256 个样本的 argmax 全是第 0 维，这就是一维主导的坍缩。
- **只居中**（温度为 1）：单样本熵 6.81，接近 $$\log K$$，每个分布几乎均匀，教师不提供任何信息。
- **居中加锐化**：单样本熵只有 0.49（每张图有明确的伪类别），batch 平均熵 5.74（256 个样本分散在 225 个不同的伪类别上），正是希望的状态。

#### 6.3.5 涌现的性质

DINO 论文最引人注目的发现是 ViT 在这种训练下自发出现的性质 [[8]](#ref-8)：

- **[CLS] 的注意力图会分割物体。** 最后一层 [CLS] token 对各个 patch 的注意力权重画成热力图，前景物体的轮廓非常清楚，不同的头关注物体的不同部分。整个训练没有用到任何分割标注或类别标签。有监督训练的 ViT 的注意力图则要散乱得多。
- **k-NN 分类就很好。** 不训练任何分类器，直接在特征空间里找 ImageNet 训练集中最近的 20 个邻居投票，ViT-S/16 达到 74.5%，线性探针 77.0%；ViT-B/8 的线性探针达到 80.1%。k-NN 和线性探针差得不多，说明特征空间本身的几何结构已经按语义组织好了。
- **patch 越小越好。** 8×8 的 patch 明显优于 16×16，代价是 token 数变成 4 倍。

### 6.4 DINOv2：通用的冻结特征

#### 6.4.1 目标和数据

DINOv2（Oquab 等，2023）[[9]](#ref-9) 的目标是做出视觉的“通用特征”：像 NLP 的预训练语言模型一样，**冻结**主干、只训练一个线性层，就能在分类、检索、深度估计、语义分割等各种任务上用。

第一个改动是数据。自监督不需要标注，但直接用未经整理的网络图片效果并不好：分布极不均衡、重复多、质量参差。DINOv2 从约 12 亿张网络图片出发，先去重，再用一组人工整理的数据集（ImageNet-22k、ImageNet-1k 训练集、Google Landmarks 等）做“种子”，在自监督特征空间里检索和种子图像相近的网络图片，得到 1.42 亿张的 **LVD-142M** [[9]](#ref-9)。整个过程只用图像之间的相似度，不用任何文字或元数据。

#### 6.4.2 训练目标

DINOv2 的损失由三部分组成 [[9]](#ref-9)：

- **图像级的 DINO 损失**：[CLS] 输出上的式 [(7)](#eq-7)，和 DINO 相同。
- **patch 级的 iBOT 损失** [[13]](#ref-13)：随机遮住学生输入的一部分 patch（教师看完整的图），让学生在被遮住的位置上输出的分布，和教师在同一位置的 patch token 输出分布一致，也是交叉熵。这相当于“在特征空间里做 MAE”：目标不是像素，而是教师给出的 patch 特征。它让**每一个 patch token** 都被直接训练成有意义的表示，而不只是 [CLS]。图像级和 patch 级用两个独立的投影头。
- **KoLeo 正则**：让一个 batch 里的特征在空间中均匀散开，

<span id="eq-9"></span>

$$
\mathcal{L}_{\text{KoLeo}} = -\frac{1}{n} \sum_{i=1}^{n} \log d_{n,i}, \qquad d_{n,i} = \min_{j \ne i} \lVert \mathbf{f}_i - \mathbf{f}_j \rVert_2 \tag{9}
$$

其中 $$\mathbf{f}_i$$ 是 batch 中第 $$i$$ 个样本经过 $$L_2$$ 归一化的特征，$$n$$ 是样本数，$$d_{n,i}$$ 是它到最近邻的距离。最近邻越近，$$-\log d_{n,i}$$ 越大，所以这一项惩罚挤在一起的特征，有利于最近邻检索。`ssl_checks.py` 里的小检查：256 个随机散开的向量 KoLeo 为 −0.13，挤在一个点附近的 256 个向量为 2.88。

此外，教师一侧的居中换成了 SwAV 的 **Sinkhorn-Knopp 归一化**：对一个 batch 的教师输出交替做行、列归一化（3 次迭代），让样本在各个伪类别上的分配更均衡，比减去滑动平均的中心更直接地防止坍缩。训练最后一小段把分辨率提高到 $$518^2$$，让模型适应更多的 patch：patch 大小为 14 时是 $$37 \times 37 = 1369$$ 个 patch token。

**蒸馏到小模型。** 先训练一个约 11 亿参数的 ViT-g/14，再把它当作教师蒸馏出 ViT-S/14、ViT-B/14、ViT-L/14；这样得到的小模型比直接从头训练的同规模模型更好 [[9]](#ref-9)。冻结的 ViT-g/14 在 ImageNet 上线性探针达到 86.5%，在深度估计、语义分割上用一个线性头就有很强的效果。

#### 6.4.3 为什么 DINOv2 的 patch 特征适合密集任务

深度估计、分割、跨图对应这类“每个像素都要回答问题”的任务（密集任务）需要每个 patch token 都携带准确的局部信息。DINOv2 在这方面明显强于 CLIP，原因可以归结为几点：

- **patch 级的训练信号**：iBOT 损失直接监督每个 patch token；CLIP 只监督 [CLS]（或池化后）的全局向量，patch token 只是间接被训练。
- **局部–整体的对应**：多裁剪要求局部视图和全局视图的表示一致，特征需要知道“这一块是物体的哪个部分”。
- **不依赖文字**：配文描述不到的几何和空间信息（表面朝向、远近、部件边界）不会被丢掉。
- **高分辨率阶段**：$$518^2$$ 输入下有上千个 patch token，空间分辨率高。

论文的可视化里，对多张图的 patch 特征做 PCA，同一类物体的相同部件（比如不同动物的头、腿）会映射到相近的颜色上，即使物体的姿态和外观差别很大。这种跨图的部件对应，正是三维生成和对应估计需要的。

#### 6.4.4 寄存器：去掉高范数的伪影 token

Darcet 等（2024）[[10]](#ref-10) 发现，大的、训练充分的 ViT（包括 DINOv2、OpenCLIP、DeiT-III，但原始 DINO 没有）的特征图里有少量**伪影 token**：它们大多出现在背景等信息量很少的位置，范数比其他 token 大一个数量级左右，注意力图在这些位置出现尖峰。进一步分析发现，这些 token 几乎不再包含自己位置的局部信息，而是被模型挪用来存储全局信息，相当于模型自己找了几个“草稿纸”位置。

修复办法很简单：在输入序列里额外加几个可学习的 token（称为**寄存器**，register），和 [CLS] 一样不对应任何图像位置，输出时直接丢掉。模型有了专门的“草稿纸”，就不再占用 patch token，伪影消失，注意力图变得干净，密集任务和无监督物体发现的效果也有提升。DINOv2 发布了带 4 个寄存器的版本。用 DINOv2 的 patch 特征做密集任务时，带寄存器的版本通常更稳妥。

#### 6.4.5 DINOv3

DINOv3（Siméoni 等，2025）[[15]](#ref-15) 把规模继续放大：约 70 亿参数的教师模型、约 17 亿张整理后的图像。规模和训练时长增大后，DINOv2 式的训练会出现密集特征随训练变差的现象（全局指标还在升，patch 特征却越来越“糊”）。DINOv3 为此加了 **Gram anchoring**：约束学生的 patch 特征两两相似度矩阵（Gram 矩阵）接近早期一个密集特征较好的教师，从而保住局部特征的质量。大模型再蒸馏成一系列 ViT 和 ConvNeXt。本站的[稀疏体素篇第 5.5 节](/deep-learning/3dgen-sparse/#55-三阶段生成)讲到的 TRELLIS.2 用的就是 DINOv3 特征。

### 6.5 怎么选，以及在本站其他文章里的用法

| | CLIP | MAE | DINO / DINOv2 |
|---|---|---|---|
| 训练信号 | 图文配对的对比学习 | 遮住 75% 的 patch，重建像素 | 同一张图不同裁剪之间的自蒸馏；DINOv2 加上 patch 级的掩码预测 |
| 需要文本吗 | 需要（4 亿对图文） | 不需要 | 不需要 |
| 典型数据 | 网络图文对 | ImageNet-1k 的图像就够 | DINO：ImageNet-1k；DINOv2：LVD-142M |
| 怎么用 | 冻结使用 | 作为初始化，再微调 | 冻结使用 |
| 擅长 | 和语言对齐的语义：零样本分类、检索、文生图的文本条件、多模态 LLM | 微调后的检测、分割（如 SAM 的编码器） | 局部几何和细节：深度、分割、跨图对应、三维生成的图像条件、生成质量评测 |
| 不擅长 | 空间细节、计数、远近 | 不微调直接用（线性探针弱） | 没有和文字对齐，不能直接做零样本分类 |

简单地说：**需要和文字打交道时用 CLIP（或 SigLIP），需要“看清楚画面的几何和细节”时用 DINOv2，打算整体微调时 MAE 是很好的初始化。** 两类特征互补，不少系统同时用两种。

本站其他文章里的用法：

- **生成模型评测**：FID 用 Inception 特征，偏向 ImageNet 的类别；近年有人改用 DINOv2 特征计算同样的 Fréchet 距离（FD-DINOv2），和人的判断更一致。见[评测指标篇第 3 节](/deep-learning/metrics/#3-在特征空间里比较)和[第 10 节](/deep-learning/metrics/#10-实际报告指标时)。
- **三维生成的图像条件**：Hunyuan3D 2.0 用 DINOv2-Giant 在 $$518^2$$ 输入下的全部 patch token 做条件，TripoSG 同时用 DINOv2（局部）和 CLIP（全局）各走一路交叉注意力，见[Vecset 篇第 5.5 节](/deep-learning/3dgen-vecset/#55-图像条件dinov2-和-clip)；LRM 的图像编码器是 DINO 预训练的 ViT，见[三维生成全景篇第 5.1 节](/deep-learning/3dgen-overview/#51-lrm-回顾)。
- **三维 latent 的输入**：TRELLIS 把多视角渲染图的 DINOv2 特征投影、平均到每个活跃体素上，作为 VAE 的输入，看中的正是 DINOv2 特征同时包含局部几何和外观，见[稀疏体素篇第 4.2 节](/deep-learning/3dgen-sparse/#42-编码多视角-dinov2-特征)；TRELLIS.2 的图像条件换成 DINOv3，见[稀疏体素篇第 5.5 节](/deep-learning/3dgen-sparse/#55-三阶段生成)和[PBR 篇第 6.1 节](/deep-learning/3dgen-pbr/#61-trellis2-的材质阶段)。
- **多模态 LLM**：LLaVA 选 CLIP 而不是 DINOv2，因为 CLIP 的特征已经和语言对齐，投影到 LLM 的词向量空间更容易，见[LLaVA 篇第 4.1 节](/deep-learning/llava/#41-为什么用-clip)。也有工作把 DINOv2 和 CLIP / SigLIP 的特征拼在一起，用 DINOv2 补充空间细节。
- **加速扩散模型训练**：REPA（Yu 等，2024）[[14]](#ref-14) 在 DiT / SiT（结构见[DiT 篇](/deep-learning/dit/)）的训练中加一个正则项：把扩散模型中间某一层的 patch 隐状态经过一个小 MLP 投影后，和干净图像的 DINOv2 patch 特征逐 patch 对齐（最大化余弦相似度）。扩散模型不必从头学出好的视觉表示，论文报告 SiT-XL/2 达到相同 FID 所需的训练步数减少了 17 倍以上。

## 7. 后续发展

| 模型 | 年份 | 相对 CLIP 的主要变化 |
|---|---|---|
| ALIGN | 2021 | 18 亿对噪声更大、几乎不过滤的图文对；EfficientNet + BERT。说明数据规模可以弥补噪声 |
| OpenCLIP [[5]](#ref-5) | 2022–2023 | 在公开的 LAION-400M / LAION-2B 上复现 CLIP 并放大。ViT-H/14 零样本 ImageNet 78.0%，ViT-bigG/14 80.1%；发现零样本效果随模型、数据、计算量按幂律提升 |
| CoCa | 2022 | 在对比损失之外加一个生成描述的解码器，两个目标一起训练 |
| EVA-CLIP | 2023 | 用 MIM 预训练的 ViT 初始化图像编码器，加上训练技巧，大幅降低训练代价 |
| SigLIP [[6]](#ref-6) | 2023 | 损失从 softmax 换成逐对的 sigmoid，见下文 |
| MetaCLIP、DFN | 2023 | 主要改进数据：按元数据平衡类别分布、用过滤网络筛选高质量图文对 |

**SigLIP 的 sigmoid 损失。** softmax 对比损失要对整行、整列做归一化，必须先把整个 batch 的相似度矩阵算出来。SigLIP 把每一对 $$(i, j)$$ 当作独立的二分类问题：“这对图文是不是配对的” [[6]](#ref-6)：

<span id="eq-10"></span>

$$
\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B} \log \sigma\big(z_{ij}\,(s\, \mathbf{u}_i^\top \mathbf{v}_j + b)\big), \qquad z_{ij} = \begin{cases} 1 & i = j \\ -1 & i \ne j \end{cases} \tag{10}
$$

$$b$$ 是一个可学习的偏置，初始化为 $$-10$$，因为负样本远多于正样本，开始时要让模型倾向于“不配对”。每一项只和一对样本有关，可以在设备之间分块计算，不需要 all-gather 整个矩阵；在小 batch 下效果明显好于 softmax 损失，batch 超过约 3.2 万后两者差别不大。SigLIP 的图像编码器后来被 PaliGemma 等多模态模型使用。

**CLIP 在生成模型里的具体用法**（补充[第 1.2 节](#12-为什么要有-clip)的表格）：

- **SD 1.x**：OpenAI CLIP ViT-L/14 的文本编码器，取最后一层 $$77 \times 768$$ 的逐 token 输出（见[Stable Diffusion 拆解第 3.4 节](/deep-learning/stable-diffusion/#34-clip-文本编码器保留全部-77-个向量)）。
- **SD 2.x**：换成 OpenCLIP ViT-H/14 的文本编码器，取倒数第二层输出（$$77 \times 1024$$）。
- **SDXL**：CLIP ViT-L 和 OpenCLIP ViT-bigG 两个文本编码器的倒数第二层输出在通道维拼接（$$768 + 1280 = 2048$$），bigG 的 pooled 向量额外加到时间嵌入上。
- **SD3、FLUX**：CLIP 的 pooled 向量作为全局条件（通过 adaLN，类似 [DiT](/deep-learning/dit/) 的类别嵌入），逐 token 的文本主要来自 T5-XXL 这样的纯语言模型，因为 CLIP 的文本编码器在长 prompt 和复杂组合关系上较弱。
- **DALL·E 2（unCLIP）**：先用一个先验模型从 CLIP 文本向量生成 CLIP 图像向量，再用扩散解码器从图像向量生成图像。
- **IP-Adapter**：CLIP 图像向量投影成几个 token，加一路 cross-attention（[IP-Adapter](/deep-learning/ip-adapter/)）。
- **LLaVA**：LLaVA-1.5 取 CLIP ViT-L/14@336 倒数第二层的 576 个 patch token（LLaVA v1 用 224 输入的 ViT-L/14，256 个 token），经 MLP 投影后作为语言模型的输入 token，详见[多模态 LLM：LLaVA](/deep-learning/llava/)。

## 8. 总结

| | ViT | CLIP | MAE / DINO（v2） |
|---|---|---|---|
| 要解决的问题 | 视觉能不能像 NLP 一样用标准 Transformer，并随规模变好 | 摆脱固定类别和人工标注，用网络图文直接监督视觉 | 不用标签也不用文字，只从图像本身学表示 |
| 输入 | 图像 | 图文对 | 图像（MAE：遮住 75% 的 patch；DINO：同一张图的多个裁剪） |
| 结构 | patch embedding + [CLS] + 可学习位置编码 + $$L$$ 个 Pre-LN block | 图像塔（ViT）+ 文本塔（causal Transformer），各自投影到 $$E$$ 维 | MAE：只看可见 patch 的 ViT 编码器 + 轻量解码器；DINO：结构相同的学生和 EMA 教师 |
| 训练目标 | 有监督分类（交叉熵） | 对称 InfoNCE，可学习温度 $$\tau$$，$$1/\tau \le 100$$ | MAE：被遮 patch 的归一化像素 MSE；DINO：教师分布和学生分布的交叉熵，教师居中加锐化；DINOv2 再加 iBOT 和 KoLeo |
| 关键超参数 | $$p$$（决定 token 数和计算量）、$$L$$、$$D$$ | batch 大小（负样本数）、温度、数据规模 | MAE：遮挡比例；DINO：教师温度、EMA 动量、裁剪个数 |
| 结论 | 数据少时不如 CNN，数据多时超过 CNN | 零样本 ImageNet 76.2%，分布偏移下更鲁棒 | MAE 微调强、线性探针弱；DINOv2 的冻结特征强（ImageNet 线性探针 86.5%），patch 特征适合密集任务 |
| 主要局限 | 需要大数据或强数据增强；单一分辨率 | 细粒度、计数、组合关系弱；batch 和算力要求高 | 不和语言对齐；大模型有高范数伪影 token（加寄存器解决） |
| 在生成模型中 | DiT 的主干结构 | SD 的文本编码器、IP-Adapter 的图像编码器、CLIP score | DINOv2 用于 FD-DINOv2 评测、三维生成的图像条件和 TRELLIS 的 VAE 输入、REPA 加速 DiT 训练 |

## 9. 自检

1. ViT-B/16 和 ViT-B/32 的参数量几乎一样，为什么 B/16 计算量大得多？
2. 不加位置编码，ViT 还能工作吗？
3. 在 224 上训练的 ViT 要在 384 上微调，位置编码怎么办？
4. 为什么 ViT 在 ImageNet-1k 上不如 ResNet，在 JFT-300M 上却超过它？
5. CLIP 的损失为什么是“对称”的？只用一个方向可以吗？
6. 温度 $$\tau$$ 太大或太小会怎样？为什么要设 $$1/\tau \le 100$$？
7. CLIP 的文本编码器为什么取 [EOT] 位置的输出？
8. Stable Diffusion 用 CLIP 文本编码器的哪个输出？和对比训练时用的有什么不同？
9. 零样本分类时，提示集成是在哪里做平均的？代价是多少？
10. SigLIP 的 sigmoid 损失相对 softmax 损失的主要好处是什么？偏置 $$b$$ 为什么初始化成 $$-10$$？
11. MAE 为什么遮 75% 的 patch，而 BERT 只遮 15% 的词？编码器为什么不处理 mask token？
12. DINO 的教师网络没有损失，它的参数从哪里来？只做居中或只做锐化分别会怎样坍缩？
13. 做深度估计或三维生成的图像条件时，为什么常用 DINOv2 而不是 CLIP 的特征？MAE 的特征为什么一般不直接冻结使用？

<details markdown="1">
<summary>参考答案</summary>

1. 参数量主要在 Transformer block 里，和 token 数无关；patch 从 32 变成 16，token 数从 49 变成 196，每层线性层的计算量变成 4 倍，注意力矩阵的计算量变成约 16 倍，总计算量约 4 倍（175 亿对 44 亿次乘加）。只有 patch embedding 和位置编码的参数量随 $$p$$ 变化。
2. 能训练，但图像变成了“patch 的集合”，模型不知道哪个 patch 在哪里。论文的消融里准确率明显下降；而一维、二维、相对位置编码之间差别很小。
3. 把 patch 部分的 $$14 \times 14$$ 个位置编码当作一张 $$D$$ 通道的图，双三次插值到 $$24 \times 24$$，[CLS] 的编码保持不变。
4. CNN 的局部性和平移等变性是写在结构里的先验，数据少时很有用；ViT 要从数据中学到这些规律，需要更多数据。数据足够多时，先验的好处消失，而 Transformer 学到的模式更灵活。DeiT 说明强数据增强和蒸馏可以部分弥补数据量。
5. 行方向让每张图在 $$B$$ 段文字中找到配对的那段（零样本分类就是这个方向），列方向让每段文字在 $$B$$ 张图中找到配对的那张（以文搜图是这个方向）。只用一个方向也能训练，但另一个方向的检索没有被直接优化；两个方向取平均，两种用法都被训练到。
6. $$\tau$$ 太大（$$1/\tau$$ 小），余弦相似度的差别被压缩，softmax 接近均匀，损失下不去；$$\tau$$ 太小，softmax 只看最难的负样本，梯度很尖，训练不稳定。CLIP 让它可学习，并把 $$1/\tau$$ 限制在 100 以内防止不稳定。
7. 文本编码器有 causal mask，只有最后一个有效 token 看到了整句话。官方代码用 `ids.argmax(-1)` 找它，前提是 [EOT] 的下标在词表中最大（padding 也用 49407 时，`argmax` 返回第一个最大值，仍然是 [EOT]）。
8. SD 1.x 用 `ln_final` 之后全部 77 个位置的逐 token 输出（$$77 \times 768$$），给 cross-attention 用；对比训练只用 [EOT] 位置的一个向量再乘投影矩阵。SDXL、SD3、FLUX 另外用到这个 pooled 向量作为全局条件。
9. 对同一个类别的多个提示的文本向量取平均再归一化，每个类别仍然只有一个向量。推理时的代价和单个提示完全一样，只是预先多算几次文本编码。
10. 每对图文的损失独立，不需要整行整列归一化，可以分块计算，不必 all-gather 整个 $$B \times B$$ 矩阵，小 batch 下效果更好。每张图有 1 个正样本、$$B-1$$ 个负样本，$$b = -10$$ 让模型开始时预测“不配对”，避免初期被大量负样本的损失主导。
11. 图像的空间冗余大，只遮一小部分时，从相邻 patch 插值就能补好，学不到整体理解；语言的信息密度高，遮 15% 已经足够难。编码器只处理 25% 的可见 patch，计算量大幅下降（线性层 1/4、注意力约 1/16，整体训练加速 3 倍以上）；而且下游任务里没有 mask token，编码器不见 mask token 就没有训练和使用时的差异。mask token 只在轻量解码器里出现。
12. 教师的参数是学生参数的指数滑动平均（$$\lambda$$ 从 0.996 按余弦升到 1），输出不传梯度。只做居中（减去教师输出的滑动平均）会把分布推向均匀，单样本熵接近 $$\log K$$；只做锐化（低温度）会让所有样本落到同一个伪类别上，单样本熵和 batch 平均熵都接近 0。两者一起用，才能做到单张图的分布尖、batch 平均的分布散。
13. 这些任务需要每个 patch 都带有准确的局部几何信息。DINOv2 有直接监督每个 patch token 的 iBOT 损失、多裁剪带来的局部–整体对应、不依赖文字，冻结的 patch 特征就适合密集任务；CLIP 只直接监督全局向量，配文也描述不到大部分几何细节。MAE 重建像素，特征里保留大量低层信息，语义是非线性编码的，线性探针明显弱于微调，所以通常作为初始化再微调。

</details>

## 10. 要点回顾

- **ViT 把图像切成 $$p \times p$$ 的 patch 当作 token**，加 [CLS] 和可学习位置编码，用标准 Pre-LN Transformer encoder 分类；patch embedding 就是核大小、步长为 $$p$$ 的卷积。
- **ViT 几乎没有图像的归纳偏置**：数据少时不如 CNN，数据多（JFT-300M）时超过 CNN；DeiT 用强数据增强和蒸馏在 ImageNet-1k 上也把它训好了。FashionMNIST 上从 1k 到 60k 张图，CNN 都比同规模的 ViT 高约 5 个百分点，ViT 连训练集都拟合得更慢。
- **位置编码是一维、可学习的**，但学出来的结构是二维的；换分辨率时对它做二维插值。
- **CLIP 是双塔模型**：ViT 图像编码器取 [CLS]，causal Transformer 文本编码器取 [EOT]，各自投影、归一化到同一个空间，用对称 InfoNCE 训练。
- **温度可学习**：$$\log(1/\tau)$$ 是参数，初始 $$\tau = 0.07$$，$$1/\tau$$ 上限 100；batch 越大负样本越多，CLIP 用了 32768。
- **零样本分类**就是用类别提示的文本向量当分类器权重；提示模板和提示集成能明显提升效果。迷你 CLIP 不用标签、只靠合成的图文对，零样本准确率 88.7%，和线性探针持平，还学会了 dark / light 这样的属性。
- **CLIP 的局限**：细粒度、计数、组合关系弱；batch 内同类样本会被当作负样本。
- **在生成模型里**：SD 用 CLIP 文本编码器的逐 token 输出，IP-Adapter 用图像向量，LLaVA 用倒数第二层的 patch token；SD3、FLUX 把 CLIP 和 T5 一起用。
- **自监督只用图像**：掩码图像建模（MAE）重建被遮住的内容，联合嵌入（对比学习、DINO）让同一张图的不同视图表示一致，后者要专门防止坍缩。
- **MAE** 遮住 75% 的 patch，编码器只看可见 patch，轻量解码器重建归一化像素，只在被遮 patch 上算损失；训练快，适合作为初始化再微调，冻结特征的线性探针较弱。
- **DINO** 让学生在全局和局部裁剪上匹配 EMA 教师在全局裁剪上的输出分布；教师居中加锐化防止坍缩；[CLS] 的注意力图自发分割物体，k-NN 就有很好的分类效果。
- **DINOv2** 在整理过的 LVD-142M 上训练，DINO 损失加 iBOT 的 patch 级损失和 KoLeo 正则，ViT-g 蒸馏到小模型；冻结的 patch 特征适合深度、分割、对应等密集任务，是本站评测指标（FD-DINOv2）、三维生成和 REPA 里用到的特征。大模型的高范数伪影 token 用寄存器解决。
- 本文的实现：ViT 与 torchvision `vit_b_16` 输出完全一致；CLIP 各配置的参数量与官方模型一致。
- **易错点**：patch 按行优先排列，位置编码和插值都依赖这个顺序；ViT 和 CLIP 的 LayerNorm eps 不同；`argmax` 找 [EOT] 要求它是词表中下标最大的 token；SD 用的是逐 token 输出，不是投影后的全局向量；不要对 `logit_scale` 做权重衰减；MAE 的损失只算被遮的 patch，`ids_restore` 是 `ids_shuffle` 的逆排列而不是它本身；DINO 的教师不传梯度，居中和锐化缺一不可；MAE 的特征要微调才好用，不要拿它当冻结特征和 DINOv2 比。
