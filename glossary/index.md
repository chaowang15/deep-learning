---
date: 2026-11-29 01:38:00 -0800
updated: 2026-12-06 20:45:00 -0800
tags: [Math, Neural Networks]
keywords: >-
  glossary, terminology, index, definitions, KL divergence, ELBO, LayerNorm, RMSNorm, RoPE, SwiGLU, GQA, KV Cache, DDPM, DDIM, classifier-free guidance, Flow Matching, LoRA, ControlNet, FlashAttention, quantization, FSDP.
summary: >-
  全站术语索引：数学、神经网络基础、生成模型、Transformer 和 LLM、三维视觉、训练与推理工程六组，每个术语一句话说明它是什么，并链接到详细讲解它的那一节。
layout: note
title: "术语表：全站术语索引"
description: "Site-wide glossary: every term used across the blog with a one-line definition and a link to the exact section that explains it in detail."
---

本页收录全站文章中反复出现的术语。每个术语给出一句话说明，右栏链接到详细讲解它的那一节（通常包括背景、动机、公式和代码）；“另见”指向从另一个角度讲解同一概念的章节。各篇文章中术语第一次出现时，也会链接到这里列出的章节。

术语按主题分为六组，组内大致按阅读顺序排列。“英文”一栏：中文术语给出英文原名，缩写给出全称；本身就是英文、没有缩写的术语留空。

<!-- glossary:start -->

## 数学

| 术语 | 英文 | 是什么 | 详细讲解 |
|---|---|---|---|
| **马尔可夫链** | Markov chain | 下一个状态只依赖当前状态的随机过程。 | [深度学习中的数学基础 · 3.5 马尔可夫链](/deep-learning/math-foundation/#35-马尔可夫链) |
| **蒙特卡洛估计** | Monte Carlo estimation | 用样本平均近似期望。 | [深度学习中的数学基础 · 4.4 蒙特卡洛估计](/deep-learning/math-foundation/#44-蒙特卡洛估计) |
| **联合高斯** | jointly Gaussian | 几个变量拼在一起服从一个多维高斯；观测其中一部分后，其余部分的条件分布仍是高斯，均值是观测值的线性函数，方差与观测值无关。 | [深度学习中的数学基础 · 5.7 联合高斯的条件分布](/deep-learning/math-foundation/#57-联合高斯的条件分布) |
| **重参数化** | reparameterization | 把随机采样写成确定函数加独立噪声，让梯度能穿过采样。 | [深度学习中的数学基础 · 5.3 重参数化](/deep-learning/math-foundation/#53-重参数化)<br>另见 [VAE 与 VQ-VAE · 4.5 重参数化](/deep-learning/generative-models-1-vae/#45-重参数化) |
| **Jacobian** | Jacobian matrix | 多元函数的一阶偏导矩阵；变量替换时，概率密度要除以正向变换 Jacobian 行列式的绝对值。 | [深度学习中的数学基础 · 6. 变量替换与 Jacobian](/deep-learning/math-foundation/#6-变量替换与-jacobian) |
| **KL 散度** | Kullback–Leibler divergence | 衡量两个分布差异的非对称量，非负，相等时为 0。 | [深度学习中的数学基础 · 7.2 KL 散度](/deep-learning/math-foundation/#72-kl-散度) |
| **JS 散度** | Jensen–Shannon divergence | KL 散度的对称、有界版本；原始 GAN 的目标等价于最小化它。 | [深度学习中的数学基础 · 7.3 JS 散度](/deep-learning/math-foundation/#73-js-散度) |
| **最大似然估计** | maximum likelihood estimation | 选让观测数据概率最大的参数。 | [深度学习中的数学基础 · 8. 最大似然估计](/deep-learning/math-foundation/#8-最大似然估计) |
| **ELBO** | evidence lower bound | 对数似然的下界，VAE 和扩散模型都通过最大化它来训练。 | [深度学习中的数学基础 · 9.2 证据下界 ELBO](/deep-learning/math-foundation/#92-证据下界-elbo)<br>另见 [扩散模型原理 · 4.2 证据下界 ELBO](/deep-learning/diffusion-study/#42-证据下界-elbo) |
| **score 函数** | score function | 对数概率密度对输入的梯度，指向概率增大的方向。 | [深度学习中的数学基础 · 10.1 定义](/deep-learning/math-foundation/#101-定义)<br>另见 [Score-based 生成模型与 SDE · 1.2 什么是 score](/deep-learning/score-sde/#12-什么是-score) |
| **Langevin 动力学** | Langevin dynamics | 只用 score 就能从分布中采样的随机迭代。 | [深度学习中的数学基础 · 10.2 Langevin 采样：只用 score 就能采样](/deep-learning/math-foundation/#102-langevin-采样只用-score-就能采样)<br>另见 [Score-based 生成模型与 SDE · 3.1 Langevin 动力学](/deep-learning/score-sde/#31-langevin-动力学) |
| **Tweedie 公式** | Tweedie's formula | 加噪样本的去噪期望可以用 score 表示，预测噪声因此等价于估计 score。 | [深度学习中的数学基础 · 10.4 Tweedie 公式：预测噪声等价于估计 score](/deep-learning/math-foundation/#104-tweedie-公式预测噪声等价于估计-score) |
| **Euler 法** | Euler method | 解 ODE 最简单的一阶方法：沿当前导数走一小步。 | [深度学习中的数学基础 · 11.2 Euler 法和 Heun 法](/deep-learning/math-foundation/#112-euler-法和-heun-法) |
| **SDE** | stochastic differential equation | 带随机噪声项的微分方程，扩散模型的连续时间写法。 | [Score-based 生成模型与 SDE · 5. 连续时间：SDE](/deep-learning/score-sde/#5-连续时间sde)<br>另见 [Score-based 生成模型与 SDE · 1.3 随机微分方程入门](/deep-learning/score-sde/#13-随机微分方程入门) |
| **SVD** | singular value decomposition | 把矩阵分解成旋转、缩放、旋转；截断它得到最佳低秩近似。 | [深度学习中的数学基础 · 12.4 SVD 与低秩近似](/deep-learning/math-foundation/#124-svd-与低秩近似) |

## 神经网络基础

| 术语 | 英文 | 是什么 | 详细讲解 |
|---|---|---|---|
| **GELU** | Gaussian Error Linear Unit | ReLU 的平滑版本，Transformer 里最常用的激活函数。 | [神经网络基础 · 2.1.3 常用激活函数](/deep-learning/nn-basics/#213-常用激活函数) |
| **SiLU** | Sigmoid Linear Unit (Swish) | z·sigmoid(z)，平滑的激活函数，扩散模型的 U-Net 和 Llama 的 MLP 都用它。 | [神经网络基础 · 2.1.3 常用激活函数](/deep-learning/nn-basics/#213-常用激活函数) |
| **GEGLU** | GELU-gated linear unit | 用 GELU 做门的门控 MLP，Stable Diffusion 的前馈层用它。 | [Stable Diffusion 拆解 · 7.3 前馈网络（GEGLU）和 BasicTransformerBlock](/deep-learning/stable-diffusion/#73-前馈网络geglu和-basictransformerblock)<br>另见 [神经网络基础 · 2.1.3 常用激活函数](/deep-learning/nn-basics/#213-常用激活函数) |
| **SwiGLU** | Swish-gated linear unit | 用 SiLU 做门的门控 MLP，Llama 等现代 LLM 的标准 MLP。 | [从 GPT-2 到 Llama · 6. SwiGLU](/deep-learning/gpt2-to-llama/#6-swiglu)<br>另见 [神经网络基础 · 2.1.3 常用激活函数](/deep-learning/nn-basics/#213-常用激活函数) |
| **softmax** |  | 把一组实数变成和为 1 的概率。 | [神经网络基础 · 2.2.1 logits 与 softmax](/deep-learning/nn-basics/#221-logits-与-softmax) |
| **logits** |  | softmax 之前的原始分数。 | [神经网络基础 · 2.2.1 logits 与 softmax](/deep-learning/nn-basics/#221-logits-与-softmax) |
| **autograd** | automatic differentiation | 按链式法则自动计算梯度。 | [神经网络基础 · 2.3 反向传播与 autograd](/deep-learning/nn-basics/#23-反向传播与-autograd)<br>另见 [GPT-2 手写反向传播 · 1. 背景](/deep-learning/gpt2-backprop/#1-背景) |
| **梯度检查** | gradient check | 用有限差分或另一套实现核对手写梯度是否正确。 | [神经网络基础 · 2.3.1 计算图和链式法则](/deep-learning/nn-basics/#231-计算图和链式法则)<br>另见 [GPT-2 手写反向传播 · 9. 拼成整个 GPT，和 autograd 对照](/deep-learning/gpt2-backprop/#9-拼成整个-gpt和-autograd-对照) |
| **向量-雅可比积** | vector-Jacobian product | 上游梯度乘以雅可比矩阵；反向传播每一层只算这个乘积，不构造雅可比本身。 | [GPT-2 手写反向传播 · 3. 每一层的接口：前向存缓存，反向收梯度](/deep-learning/gpt2-backprop/#3-每一层的接口前向存缓存反向收梯度) |
| **零初始化** | zero initialization | 把新加模块的最后一层初始化为 0，让它一开始什么都不做。 | [神经网络基础 · 3.1.2 零初始化：让新模块从“什么都不做”开始](/deep-learning/nn-basics/#312-零初始化让新模块从什么都不做开始)<br>另见 [ControlNet · 4.3 为什么要零初始化](/deep-learning/controlnet/#43-为什么要零初始化)；[DiT · 5.4 adaLN-Zero：每个 block 从恒等映射开始](/deep-learning/dit/#54-adaln-zero每个-block-从恒等映射开始) |
| **交叉熵** | cross-entropy | 真实类别的负对数概率，分类和语言模型的标准损失。 | [神经网络基础 · 2.2.2 交叉熵与 one-hot](/deep-learning/nn-basics/#222-交叉熵与-one-hot) |
| **梯度消失** | vanishing gradients | 梯度在深层网络里逐层连乘后变得极小，前面的层几乎学不动；反过来变得极大叫梯度爆炸。 | [神经网络基础 · 2.3.3 梯度消失与爆炸](/deep-learning/nn-basics/#233-梯度消失与爆炸) |
| **Kaiming 初始化** | Kaiming (He) initialization | 按输入维度设定权重方差，让每层输出的方差保持不变。 | [神经网络基础 · 3.1.1 为什么方差很重要](/deep-learning/nn-basics/#311-为什么方差很重要) |
| **AdamW** | Adam with decoupled weight decay | 带解耦权重衰减的 Adam 优化器，现在训练大模型的默认选择。 | [神经网络基础 · 3.2.1 从 SGD 到 AdamW](/deep-learning/nn-basics/#321-从-sgd-到-adamw) |
| **warmup** | learning-rate warmup | 训练开始时让学习率从很小线性增大，避免初期不稳定。 | [神经网络基础 · 3.2.2 学习率调度](/deep-learning/nn-basics/#322-学习率调度) |
| **余弦调度** | cosine schedule | 学习率按余弦曲线从峰值平滑降到最小值。 | [神经网络基础 · 3.2.2 学习率调度](/deep-learning/nn-basics/#322-学习率调度) |
| **EMA** | exponential moving average | 参数的指数滑动平均，扩散模型用 EMA 权重采样。 | [神经网络基础 · 3.2.3 EMA：参数的滑动平均](/deep-learning/nn-basics/#323-ema参数的滑动平均) |
| **过拟合** | overfitting | 训练误差很低、在新数据上误差明显更高：模型记住了训练数据的噪声。 | [神经网络基础 · 3.3.1 欠拟合、过拟合与泛化](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化) |
| **正则化** | regularization | 防止过拟合的各种方法（L2 / L1 惩罚、dropout、数据增强等），不是归一化。 | [神经网络基础 · 3.3.2 正则化：L2 与 L1](/deep-learning/nn-basics/#332-正则化l2-与-l1) |
| **dropout** |  | 训练时随机把一部分激活置零的正则化方法。 | [神经网络基础 · 3.3.3 Dropout](/deep-learning/nn-basics/#333-dropout) |
| **感受野** | receptive field | 输出的一个位置能看到的输入区域大小。 | [神经网络基础 · 4.1.2 下采样与感受野](/deep-learning/nn-basics/#412-下采样与感受野) |
| **转置卷积** | transposed convolution | 把特征图放大的可学习上采样层。 | [神经网络基础 · 4.1.3 转置卷积](/deep-learning/nn-basics/#413-转置卷积) |
| **残差连接** | residual connection | 输出等于输入加上一个分支，让深层网络容易训练。 | [神经网络基础 · 4.2 残差连接](/deep-learning/nn-basics/#42-残差连接) |
| **BatchNorm** | batch normalization | 在 batch 维上做归一化。 | [神经网络基础 · 4.3.1 四种归一化](/deep-learning/nn-basics/#431-四种归一化) |
| **LayerNorm** | layer normalization | 对每个样本的特征维减均值、除以标准差，Transformer 的标准归一化。 | [神经网络基础 · 4.3.1 四种归一化](/deep-learning/nn-basics/#431-四种归一化) |
| **GroupNorm** | group normalization | 把通道分组后在组内归一化，U-Net 常用。 | [神经网络基础 · 4.3.1 四种归一化](/deep-learning/nn-basics/#431-四种归一化) |
| **RMSNorm** | root mean square normalization | LayerNorm 去掉减均值和偏置，只除以均方根。 | [从 GPT-2 到 Llama · 4. RMSNorm](/deep-learning/gpt2-to-llama/#4-rmsnorm)<br>另见 [神经网络基础 · 4.3.1 四种归一化](/deep-learning/nn-basics/#431-四种归一化) |
| **adaLN** | adaptive layer normalization | 用条件（时间步、类别）预测归一化后的缩放和平移。 | [DiT · 5.3 adaLN：让条件控制每一层的归一化](/deep-learning/dit/#53-adaln让条件控制每一层的归一化)<br>另见 [神经网络基础 · 4.3.2 条件归一化](/deep-learning/nn-basics/#432-条件归一化) |
| **自编码器** | autoencoder | 把输入压缩成低维编码再重建的网络。 | [神经网络基础 · 4.4.1 AutoEncoder](/deep-learning/nn-basics/#441-autoencoder) |
| **U-Net** |  | 带跳跃连接的编码器-解码器卷积网络，扩散模型的经典去噪网络。 | [神经网络基础 · 4.4.2 U-Net](/deep-learning/nn-basics/#442-u-net)<br>另见 [DDPM 从零实现 · 6. 噪声预测网络](/deep-learning/ddpm-from-scratch/#6-噪声预测网络)；[Stable Diffusion 拆解 · 6. U-Net：带时间和文本条件的去噪网络](/deep-learning/stable-diffusion/#6-u-net带时间和文本条件的去噪网络) |
| **Embedding** | embedding layer | 把离散的 id 映射成可学习的向量。 | [神经网络基础 · 4.5.1 Embedding](/deep-learning/nn-basics/#451-embedding) |
| **RNN** | recurrent neural network | 按时间步循环处理序列的网络。 | [神经网络基础 · 4.5.2 RNN](/deep-learning/nn-basics/#452-rnn)<br>另见 [Transformer · 1.2 以 RNN 为代表的 seq2seq 模型原理](/deep-learning/transformer-study/#12-以-rnn-为代表的-seq2seq-模型原理) |

## 生成模型

| 术语 | 英文 | 是什么 | 详细讲解 |
|---|---|---|---|
| **VAE** | variational autoencoder | 把数据编码成高斯 latent 再解码，用 ELBO 训练的生成模型。 | [VAE 与 VQ-VAE · 4. VAE 原理推导](/deep-learning/generative-models-1-vae/#4-vae-原理推导) |
| **VQ-VAE** | vector-quantized variational autoencoder | latent 是离散码本索引的 VAE。 | [VAE 与 VQ-VAE · 7. VQ-VAE：离散的 latent](/deep-learning/generative-models-1-vae/#7-vq-vae离散的-latent) |
| **GAN** | generative adversarial network | 生成器和判别器对抗训练的生成模型。 | [GAN · 3. GAN 原理和推导](/deep-learning/generative-models-2-gan/#3-gan-原理和推导) |
| **WGAN** | Wasserstein GAN | 用 Wasserstein 距离代替 JS 散度的 GAN，训练更稳定。 | [GAN · 5.2 WGAN 和 WGAN-GP](/deep-learning/generative-models-2-gan/#52-wgan-和-wgan-gp) |
| **FID** | Fréchet Inception Distance | 生成图和真实图的 Inception 特征各拟合一个高斯，两者的 Fréchet 距离；越小越好。 | [生成模型的评测 · 5. FID](/deep-learning/metrics/#5-fid) |
| **Inception Score** | IS | 生成图的类别预测是否明确、整体类别是否均匀；不看真实数据。 | [生成模型的评测 · 4. Inception Score](/deep-learning/metrics/#4-inception-score) |
| **KID** | Kernel Inception Distance | 在特征上用多项式核算 MMD²，是 FID 的无偏替代。 | [生成模型的评测 · 6. KID](/deep-learning/metrics/#6-kid) |
| **精确率与召回率** | precision and recall | 生成样本落在真实数据流形上的比例（质量）和真实样本被生成数据覆盖的比例（多样性）。 | [生成模型的评测 · 7. 精确率与召回率](/deep-learning/metrics/#7-精确率与召回率) |
| **CLIP score** |  | 生成图和 prompt 的 CLIP 向量的余弦相似度，衡量图文一致性。 | [生成模型的评测 · 8. 条件生成：CLIP score](/deep-learning/metrics/#8-条件生成clip-score) |
| **PatchGAN** |  | 对图像的每个局部块分别判真假的判别器。 | [GAN · 5.4 图像翻译：Pix2Pix、PatchGAN 和 CycleGAN](/deep-learning/generative-models-2-gan/#54-图像翻译pix2pixpatchgan-和-cyclegan) |
| **VQGAN** | vector-quantized GAN | 加了感知损失和 PatchGAN 判别器的 VQ-VAE，重建更清晰。 | [GAN · 5.6 VQGAN](/deep-learning/generative-models-2-gan/#56-vqgan) |
| **DDPM** | denoising diffusion probabilistic model | 逐步加噪、训练网络预测噪声、再逐步去噪的扩散模型。 | [扩散模型原理 · 1.1 扩散模型在做什么](/deep-learning/diffusion-study/#11-扩散模型在做什么)<br>另见 [DDPM 从零实现 · 0. 全文路线](/deep-learning/ddpm-from-scratch/#0-全文路线) |
| **噪声调度** | noise schedule | 每个时间步加多少噪声的设定。 | [DDPM 从零实现 · 4. 噪声调度（noise schedule）](/deep-learning/ddpm-from-scratch/#4-噪声调度noise-schedule)<br>另见 [扩散模型原理 · 3.5 noise schedule 的选择](/deep-learning/diffusion-study/#35-noise-schedule-的选择) |
| **DDIM** | denoising diffusion implicit model | 和 DDPM 共用训练好的网络、但能跳步的确定性采样器。 | [DDIM · 3. 构造能跳步的反向过程](/deep-learning/ddim/#3-构造能跳步的反向过程) |
| **DDIM 反演** | DDIM inversion | 把 DDIM 反过来跑，从图像找回对应的初始噪声。 | [DDIM · 6. DDIM 反演：从图像找回噪声](/deep-learning/ddim/#6-ddim-反演从图像找回噪声) |
| **CFG** | classifier-free guidance | 同时算有条件和无条件预测，沿两者之差外推，加强条件。 | [DDPM 从零实现 · 10.2 Classifier-free guidance（CFG）](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg) |
| **负向提示** | negative prompt | CFG 里用一段“不想要什么”的提示代替空提示做无条件分支，生成结果被推离它。 | [Stable Diffusion 拆解 · 10.1 负向提示（negative prompt）](/deep-learning/stable-diffusion/#101-负向提示negative-prompt) |
| **SDEdit** | Stochastic Differential Editing | 把输入图加噪到中间时间步再去噪：强度越大越像新生成，越小越忠于原图。 | [Stable Diffusion 拆解 · 10.2 图生图（img2img）](/deep-learning/stable-diffusion/#102-图生图img2img) |
| **局部重绘** | inpainting | 只重新生成掩码内的区域：每步把掩码外换回原图的加噪版本，或者用把掩码和原图 latent 拼进输入的专用模型。 | [Stable Diffusion 拆解 · 10.3 局部重绘（inpainting）](/deep-learning/stable-diffusion/#103-局部重绘inpainting) |
| **Textual Inversion** |  | 冻结整个模型，只为一个新词学一个 token embedding，用来表示特定的物体或风格。 | [Stable Diffusion 拆解 · 10.4 Textual Inversion：只学一个新词](/deep-learning/stable-diffusion/#104-textual-inversion只学一个新词) |
| **v-prediction** | velocity prediction | 网络预测噪声和图像的一个线性组合 v，而不是噪声本身。 | [DDPM 从零实现 · 11.1 三种预测目标](/deep-learning/ddpm-from-scratch/#111-三种预测目标) |
| **信噪比** | signal-to-noise ratio (SNR) | 某个时间步里信号和噪声的方差之比。 | [DDPM 从零实现 · 11.2 信噪比（SNR）和误差放大](/deep-learning/ddpm-from-scratch/#112-信噪比snr和误差放大) |
| **Flow Matching** |  | 直接回归把噪声搬到数据的速度场，用 ODE 生成。 | [Flow Matching 与 Rectified Flow · 4. Flow Matching](/deep-learning/flow-matching/#4-flow-matching) |
| **Rectified Flow** |  | 用直线路径的 Flow Matching，并用 Reflow 把生成轨迹拉直。 | [Flow Matching 与 Rectified Flow · 5. Rectified Flow：直线路径与 Reflow](/deep-learning/flow-matching/#5-rectified-flow直线路径与-reflow) |
| **概率流 ODE** | probability flow ODE | 和扩散 SDE 有相同边缘分布的确定性 ODE。 | [Score-based 生成模型与 SDE · 6. 概率流 ODE](/deep-learning/score-sde/#6-概率流-ode) |
| **NCSN** | noise conditional score network | 在多个噪声级别上学 score、用退火 Langevin 采样的模型。 | [Score-based 生成模型与 SDE · 4. NCSN：多个噪声级别](/deep-learning/score-sde/#4-ncsn多个噪声级别) |
| **LDM** | latent diffusion model | 先用自编码器压缩图像，在 latent 空间里做扩散。 | [Latent Diffusion（LDM） · 4. 论文的整体结构](/deep-learning/latent-diffusion/#4-论文的整体结构) |
| **交叉注意力** | cross-attention | Q 来自图像特征、K 和 V 来自条件（如文本）的注意力，把条件注入网络。 | [Latent Diffusion（LDM） · 8.1 cross-attention：通用的条件接口](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)<br>另见 [Stable Diffusion 拆解 · 6.5 Spatial cross-attention：把文本注入特征图](/deep-learning/stable-diffusion/#65-spatial-cross-attention把文本注入特征图)；[Transformer · 3.8 Decoder 全流程](/deep-learning/transformer-study/#38-decoder-全流程) |
| **Stable Diffusion** |  | 开源的文本到图像 latent diffusion 模型。 | [Stable Diffusion 拆解 · 1.2 整体流程：训练和推理两条数据流](/deep-learning/stable-diffusion/#12-整体流程训练和推理两条数据流) |
| **DiT** | Diffusion Transformer | 用 Transformer 代替 U-Net 做去噪网络的扩散模型。 | [DiT · 3. 整体结构和前向过程](/deep-learning/dit/#3-整体结构和前向过程) |
| **adaLN-Zero** | adaLN with zero-initialized gates | adaLN 加上初始化为零的门控，让每个 block 从恒等映射开始。 | [DiT · 5.4 adaLN-Zero：每个 block 从恒等映射开始](/deep-learning/dit/#54-adaln-zero每个-block-从恒等映射开始) |
| **LoRA** | low-rank adaptation | 冻结原权重，只训练一个低秩增量 BA 的微调方法。 | [LoRA · 4. LoRA 的公式](/deep-learning/lora/#4-lora-的公式) |
| **DreamBooth** |  | 用几张图把特定人物或物体绑定到一个稀有词上的微调方法。 | [LoRA · 8.1 DreamBooth 的做法](/deep-learning/lora/#81-dreambooth-的做法) |
| **ControlNet** |  | 复制编码器、用零卷积接回 U-Net，用边缘、姿态等图控制生成。 | [ControlNet · 4. 结构和公式](/deep-learning/controlnet/#4-结构和公式) |
| **零卷积** | zero convolution | 权重和偏置都初始化为 0 的 1×1 卷积。 | [ControlNet · 5.1 零卷积](/deep-learning/controlnet/#51-零卷积) |
| **T2I-Adapter** | text-to-image adapter | 用一个小网络把控制图变成多尺度特征，加到 U-Net 编码器上。 | [T2I-Adapter · 4. 结构和公式](/deep-learning/t2i-adapter/#4-结构和公式) |
| **IP-Adapter** | image prompt adapter | 用解耦的 cross-attention 把参考图像的 CLIP 特征注入 U-Net。 | [IP-Adapter · 4. 结构和公式](/deep-learning/ip-adapter/#4-结构和公式) |
| **一致性模型** | consistency model | 学习把轨迹上任意一点直接映射到终点，一步或几步生成。 | [一致性模型 · 3. 一致性模型](/deep-learning/consistency-models/#3-一致性模型) |
| **LCM** | latent consistency model | 把一致性蒸馏用到 Stable Diffusion 的 latent 空间，4 步左右出图。 | [一致性模型 · 6. LCM：把一致性蒸馏用到 Stable Diffusion](/deep-learning/consistency-models/#6-lcm把一致性蒸馏用到-stable-diffusion) |
| **DMD** | distribution matching distillation | 分布匹配蒸馏：用真假两个 score 的差训练一步生成器。 | [实时视频扩散的关键技术 · 4. DMD：分布匹配蒸馏](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏) |
| **Diffusion Forcing** |  | 每一帧用不同噪声水平训练，让视频扩散模型可以逐帧因果生成。 | [实时视频扩散的关键技术 · 6.2 Diffusion Forcing](/deep-learning/fast-video-diffusion/#62-diffusion-forcing) |
| **Self-Forcing** |  | 训练时就让模型用自己生成的帧做上下文，消除训练和推理的不一致。 | [实时视频扩散的关键技术 · 7. Self-Forcing：训练时就像推理一样](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样) |
| **曝光偏差** | exposure bias | 训练时看真实上下文、推理时看自己的输出，导致误差累积。 | [实时视频扩散的关键技术 · 7.1 问题：exposure bias](/deep-learning/fast-video-diffusion/#71-问题exposure-bias) |

## Transformer 和 LLM

| 术语 | 英文 | 是什么 | 详细讲解 |
|---|---|---|---|
| **Transformer** |  | 完全基于注意力的序列模型，由注意力、MLP、残差和归一化堆叠而成。 | [Transformer · 3.1 Transformer 流程图](/deep-learning/transformer-study/#31-transformer-流程图) |
| **自注意力** | self-attention | 序列中每个位置用 Q、K 内积对所有位置加权求和 V。 | [Transformer · 3.4 缩放点积注意力（单头）](/deep-learning/transformer-study/#34-缩放点积注意力单头) |
| **多头注意力** | multi-head attention | 把注意力拆成几个头并行计算再拼接。 | [Transformer · 3.5 多头注意力](/deep-learning/transformer-study/#35-多头注意力) |
| **ViT** | Vision Transformer | 把图像切成 patch 当作 token 的 Transformer。 | [ViT 与 CLIP · 3. ViT](/deep-learning/vit-clip/#3-vit) |
| **CLIP** | Contrastive Language–Image Pre-training | 用对比学习对齐图像和文本的双编码器模型。 | [ViT 与 CLIP · 4. CLIP](/deep-learning/vit-clip/#4-clip) |
| **T5** | Text-to-Text Transfer Transformer | 用 span corruption 在纯文本上预训练的编码器-解码器 Transformer；SD3、FLUX、Imagen、Wan 只用它的编码器做文本条件。 | [Stable Diffusion 拆解 · 11.3 SD3 与 T5 文本编码器](/deep-learning/stable-diffusion/#113-sd3-与-t5-文本编码器) |
| **自监督学习** | self-supervised learning | 不用人工标签，从数据本身构造训练信号（遮住再重建、不同视角的一致性）来学表征。 | [ViT 与 CLIP · 6.1 为什么要自监督](/deep-learning/vit-clip/#61-为什么要自监督) |
| **MAE** | Masked Autoencoder | 随机遮住 75% 的 patch，编码器只看可见部分，解码器重建被遮住的像素。 | [ViT 与 CLIP · 6.2 MAE：遮住大部分 patch 再重建](/deep-learning/vit-clip/#62-mae遮住大部分-patch-再重建) |
| **DINO** | self-distillation with no labels | 学生网络匹配 EMA 教师在不同裁剪上的输出分布，靠居中和锐化防止坍缩。 | [ViT 与 CLIP · 6.3 DINO：没有标签的自蒸馏](/deep-learning/vit-clip/#63-dino没有标签的自蒸馏) |
| **patch embedding** |  | 把图像切成小块并线性投影成 token。 | [ViT 与 CLIP · 3.2 Patch embedding](/deep-learning/vit-clip/#32-patch-embedding)<br>另见 [DiT · 4.1 Patchify](/deep-learning/dit/#41-patchify) |
| **decoder-only** | decoder-only Transformer | 只有带因果掩码的解码器的 Transformer，GPT 系列的结构。 | [LLM 基础 · 5.1 从编码器-解码器到只有解码器](/deep-learning/llm-basics/#51-从编码器-解码器到只有解码器) |
| **因果掩码** | causal mask | 让每个位置只能看到它之前的位置。 | [LLM 基础 · 5.2 因果掩码](/deep-learning/llm-basics/#52-因果掩码) |
| **BPE** | byte pair encoding | 从字节或字符开始反复合并最常见相邻对的分词算法。 | [LLM 基础 · 4.2 BPE 的训练](/deep-learning/llm-basics/#42-bpe-的训练) |
| **困惑度** | perplexity | 交叉熵的指数，可以理解为模型平均在几个 token 之间犹豫。 | [LLM 基础 · 3.2 训练目标：交叉熵和困惑度](/deep-learning/llm-basics/#32-训练目标交叉熵和困惑度) |
| **温度** | temperature | 采样前把 logits 除以 T：T 越小越确定，越大越随机。 | [LLM 基础 · 6.3 温度](/deep-learning/llm-basics/#63-温度) |
| **top-p** | nucleus sampling | 只在累积概率达到 p 的最小 token 集合里采样。 | [LLM 基础 · 6.4 top-k 和 top-p](/deep-learning/llm-basics/#64-top-k-和-top-p) |
| **top-k** | top-k sampling | 只在概率最高的 k 个 token 里采样。 | [LLM 基础 · 6.4 top-k 和 top-p](/deep-learning/llm-basics/#64-top-k-和-top-p) |
| **MoE** | mixture of experts | 把 FFN 换成多个专家，每个 token 由路由只选其中几个计算；参数多而每个 token 的计算少。 | [混合专家模型 MoE · 3. MoE 层](/deep-learning/moe/#3-moe-层) |
| **负载均衡** | load balancing (MoE) | 让 MoE 的各个专家分到差不多的 token，常用辅助损失或选专家时的偏置。 | [混合专家模型 MoE · 4. 负载均衡](/deep-learning/moe/#4-负载均衡) |
| **多模态 LLM** | multimodal LLM (MLLM), vision-language model | 能以图片和文字为输入、输出文字的 LLM，常见结构是视觉编码器 + 投影层 + LLM。 | [多模态 LLM · 1. 背景](/deep-learning/llava/#1-背景) |
| **LLaVA** | Large Language and Vision Assistant | 把 CLIP 的 patch 特征经投影层变成视觉 token，拼在文字前送进 LLM 的多模态模型。 | [多模态 LLM · 3. 整体结构](/deep-learning/llava/#3-整体结构) |
| **视觉 token** | visual tokens | 图像特征经投影后得到的、放进 LLM 输入序列的向量。 | [多模态 LLM · 3. 整体结构](/deep-learning/llava/#3-整体结构) |
| **视觉指令微调** | visual instruction tuning | 用带图片的指令对话数据微调多模态 LLM。 | [多模态 LLM · 6.2 第二阶段：视觉指令微调](/deep-learning/llava/#62-第二阶段视觉指令微调) |
| **Q-Former** | Querying Transformer | BLIP-2 的接口模块：32 个可学习查询通过交叉注意力从图像特征中提取信息。 | [多模态 LLM · 9.2 BLIP-2：Q-Former 压缩，作为输入前缀](/deep-learning/llava/#92-blip-2q-former-压缩作为输入前缀) |
| **Perceiver Resampler** |  | Flamingo 用固定数量的可学习查询把视觉特征压缩成 64 个向量的模块。 | [多模态 LLM · 9.1 Flamingo：交叉注意力插在 LLM 内部](/deep-learning/llava/#91-flamingo交叉注意力插在-llm-内部) |
| **beam search** |  | 每步保留若干个得分最高的候选序列的解码方法。 | [LLM 基础 · 6.2 贪心和 beam search](/deep-learning/llm-basics/#62-贪心和-beam-search) |
| **scaling law** |  | 损失随参数量、数据量、算力按幂律下降的经验规律。 | [LLM 基础 · 7.1 损失随规模按幂律下降](/deep-learning/llm-basics/#71-损失随规模按幂律下降) |
| **Chinchilla** |  | 给定算力下参数量和训练 token 数的最优配比，约 1:20。 | [LLM 基础 · 7.2 Chinchilla：算力最优的配比](/deep-learning/llm-basics/#72-chinchilla算力最优的配比) |
| **上下文学习** | in-context learning | 不更新参数，只在提示里给几个例子，模型就能完成新任务。 | [LLM 基础 · 8.1 上下文学习](/deep-learning/llm-basics/#81-上下文学习) |
| **SFT** | supervised fine-tuning | 用示范对话继续训练预训练模型，损失和预训练相同，只在回答部分计算。 | [后训练实战 · 5. SFT](/deep-learning/sft-dpo/#5-sft)<br>另见 [LLM 基础 · 8.2 监督微调（SFT）](/deep-learning/llm-basics/#82-监督微调sft) |
| **RLHF** | reinforcement learning from human feedback | 用人类偏好训练奖励模型，再用强化学习优化语言模型。 | [LLM 基础 · 8.3 RLHF：用人的偏好继续优化](/deep-learning/llm-basics/#83-rlhf用人的偏好继续优化)<br>另见 [后训练实战 · 7.1 RLHF 的目标](/deep-learning/sft-dpo/#71-rlhf-的目标) |
| **DPO** | direct preference optimization | 不训练奖励模型，直接用偏好对优化语言模型：提高好回答、降低差回答相对参考模型的对数概率。 | [后训练实战 · 7. DPO 的推导](/deep-learning/sft-dpo/#7-dpo-的推导)<br>另见 [LLM 基础 · 8.4 DPO：不训练奖励模型](/deep-learning/llm-basics/#84-dpo不训练奖励模型) |
| **对话模板** | chat template | 把对话（角色和内容）转成模型输入序列的规则，用特殊 token 标出谁在说话、一轮在哪里结束。 | [后训练实战 · 4.1 特殊 token 和模板](/deep-learning/sft-dpo/#41-特殊-token-和模板) |
| **偏好对** | preference pair | 同一个提示下一好（chosen）一差（rejected）的两个回答，偏好优化的训练数据。 | [后训练实战 · 6.2 偏好从哪来](/deep-learning/sft-dpo/#62-偏好从哪来) |
| **on-policy** |  | 训练数据由当前模型自己生成；来自其他模型的数据叫 off-policy。 | [后训练实战 · 6.2 偏好从哪来](/deep-learning/sft-dpo/#62-偏好从哪来) |
| **Bradley–Terry 模型** | Bradley–Terry model | 假设 A 好于 B 的概率是两者得分之差的 sigmoid；奖励模型和 DPO 都建立在它上面。 | [后训练实战 · 7.1 RLHF 的目标](/deep-learning/sft-dpo/#71-rlhf-的目标) |
| **隐式奖励** | implicit reward | β 乘以策略和参考模型对数概率之比；DPO 训练的模型本身就定义了这个奖励。 | [后训练实战 · 7.3 把奖励写成策略的函数](/deep-learning/sft-dpo/#73-把奖励写成策略的函数) |
| **参考模型** | reference model | 偏好优化中冻结的 SFT 模型，策略的变化都相对它来衡量，并受 β 约束不偏离太远。 | [后训练实战 · 7.5 β 和参考模型](/deep-learning/sft-dpo/#75-β-和参考模型) |
| **RFT** | rejection sampling fine-tuning | 从模型自己的采样里挑出好的（如答对的）回答，再用它们做 SFT。 | [后训练实战 · 9. 实验](/deep-learning/sft-dpo/#9-实验) |
| **GRPO** | group relative policy optimization | 每个提示采样一组回答，用组内平均奖励作基线算优势，不需要价值模型的强化学习算法。 | [推理模型的强化学习 · 5. GRPO](/deep-learning/grpo/#5-grpo) |
| **重要性采样** | importance sampling | 从另一个分布采样、按两个分布的概率之比加权来估计期望；也泛指把样本集中到贡献大的地方。 | [深度学习中的数学基础 · 4.5 重要性采样](/deep-learning/math-foundation/#45-重要性采样)<br>另见 [推理模型的强化学习 · 4.1 重要性比率和裁剪](/deep-learning/grpo/#41-重要性比率和裁剪)；[NeRF · 6.3 和重要性采样的关系](/deep-learning/nerf/#63-和重要性采样的关系) |
| **PPO** | proximal policy optimization | 裁剪重要性比率、让一批采样能安全地更新多次的策略梯度算法；RLHF 的标准选择。 | [推理模型的强化学习 · 4. PPO](/deep-learning/grpo/#4-ppo) |
| **策略梯度** | policy gradient | 用对数导数技巧对“采样后打分”求梯度：按奖励（或优势）加权的 log 概率的梯度。 | [推理模型的强化学习 · 3. 策略梯度](/deep-learning/grpo/#3-策略梯度) |
| **价值模型** | value model (critic) | PPO 中预测“从当前位置往后能拿多少奖励”的模型，用作每个 token 的基线。 | [推理模型的强化学习 · 4.2 价值模型和 KL 惩罚](/deep-learning/grpo/#42-价值模型和-kl-惩罚) |
| **RLVR** | reinforcement learning with verifiable rewards | 奖励来自可以直接执行的检查（比对答案、运行测试）而不是奖励模型的强化学习。 | [推理模型的强化学习 · 1.1 推理模型和可验证的奖励](/deep-learning/grpo/#11-推理模型和可验证的奖励) |
| **思维链** | chain of thought | 回答之前先写出的中间推理步骤；推理模型的回答里通常很长。 | [推理模型的强化学习 · 1.1 推理模型和可验证的奖励](/deep-learning/grpo/#11-推理模型和可验证的奖励)<br>另见 [推理模型的强化学习 · 8. 实验二：学会分步推理](/deep-learning/grpo/#8-实验二学会分步推理) |
| **权重共享** | weight tying | 输入 embedding 和输出层用同一个矩阵。 | [GPT-2 从零实现 · 6.1 Embedding、权重共享和前向](/deep-learning/gpt2-from-scratch/#61-embedding权重共享和前向) |
| **pre-LN** | pre-layer normalization | 归一化放在子层之前、残差流本身不归一化的 block 结构。 | [GPT-2 从零实现 · 5.2 Block：pre-LN 和残差流](/deep-learning/gpt2-from-scratch/#52-blockpre-ln-和残差流) |
| **位置编码** | positional encoding | 给每个位置加上一个和位置有关的向量，让本身不区分顺序的注意力知道 token 的先后；可以是固定的正弦编码，也可以是学出来的。 | [Transformer · 3.2.2 位置编码](/deep-learning/transformer-study/#322-位置编码)<br>另见 [ViT 与 CLIP · 3.4 位置编码](/deep-learning/vit-clip/#34-位置编码)；[DiT · 4.2 二维 sin-cos 位置编码](/deep-learning/dit/#42-二维-sin-cos-位置编码)；[NeRF · 5. 位置编码](/deep-learning/nerf/#5-位置编码)；[从 GPT-2 到 Llama · 5. RoPE：旋转位置编码](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码) |
| **RoPE** | rotary position embedding | 按位置旋转 Q 和 K，让注意力分数只依赖相对位置。 | [从 GPT-2 到 Llama · 5. RoPE：旋转位置编码](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码) |
| **GQA** | grouped-query attention | 几个查询头共用一组 K、V，缩小 KV Cache。 | [从 GPT-2 到 Llama · 7.2 MHA、MQA、GQA](/deep-learning/gpt2-to-llama/#72-mhamqagqa)<br>另见 [高效推理 · 3.3 KV Cache 的显存，以及 MQA、GQA、MLA](/deep-learning/efficient-inference/#33-kv-cache-的显存以及-mqagqamla) |

## 三维视觉

| 术语 | 英文 | 是什么 | 详细讲解 |
|---|---|---|---|
| **旋转矩阵** | rotation matrix | 行列式为 1 的正交矩阵；三列是旋转后的三根坐标轴。 | [三维基础 · 3.2 旋转矩阵](/deep-learning/3d-basics/#32-旋转矩阵) |
| **齐次坐标** | homogeneous coordinates | 在坐标后补一个 1（方向补 0），把旋转加平移写成一个 4×4 矩阵乘法。 | [三维基础 · 3.3 刚体变换和齐次坐标](/deep-learning/3d-basics/#33-刚体变换和齐次坐标) |
| **欧拉角** | Euler angles | 绕三根坐标轴依次转三个角；直观，但有 12 种约定和万向节锁。 | [三维基础 · 4.1 欧拉角](/deep-learning/3d-basics/#41-欧拉角) |
| **万向节锁** | gimbal lock | 中间那个角到 ±90° 时，第一和第三个角转的是同一根轴，丢掉一个自由度。 | [三维基础 · 4.1 欧拉角](/deep-learning/3d-basics/#41-欧拉角) |
| **轴角** | axis-angle | 单位转轴乘以转角得到的 3 维向量；指数映射把它变成旋转矩阵。 | [三维基础 · 4.2 轴角与旋转向量](/deep-learning/3d-basics/#42-轴角与旋转向量) |
| **Rodrigues 公式** | Rodrigues' formula | 由转轴和转角直接写出旋转矩阵的公式，即反对称矩阵的矩阵指数。 | [三维基础 · 4.2 轴角与旋转向量](/deep-learning/3d-basics/#42-轴角与旋转向量) |
| **四元数** | quaternion | 用半角的 cos 和 sin 组成的 4 维单位向量表示旋转；q 和 −q 是同一个旋转。 | [三维基础 · 4.3 四元数](/deep-learning/3d-basics/#43-四元数) |
| **slerp** | spherical linear interpolation | 沿球面大圆、以恒定角速度在两个单位向量（或四元数）之间插值。 | [DDIM · 7.4 噪声空间插值](/deep-learning/ddim/#74-噪声空间插值)<br>另见 [三维基础 · 5. 旋转的插值](/deep-learning/3d-basics/#5-旋转的插值) |
| **6D 旋转表示** | 6D rotation representation | 用旋转矩阵的前两列表示旋转、Gram-Schmidt 还原；连续，适合做网络输出。 | [三维基础 · 4.4 6D 表示和表示的连续性](/deep-learning/3d-basics/#44-6d-表示和表示的连续性) |
| **相机内参** | camera intrinsics | 焦距和主点组成的矩阵 K，把相机坐标系里的点投到像素。 | [三维基础 · 6.1 针孔相机和内参](/deep-learning/3d-basics/#61-针孔相机和内参) |
| **相机外参** | camera extrinsics | 相机在世界里的位置和朝向，写成世界到相机（或相机到世界）的刚体变换。 | [三维基础 · 6.2 外参](/deep-learning/3d-basics/#62-外参) |
| **正向运动学** | forward kinematics (FK) | 由各关节相对父关节的局部变换，沿骨骼层级累乘出每个关节的全局变换：G_j = G_parent L_j。 | [三维动画基础 · 3.3 正向运动学](/deep-learning/3d-animation/#33-正向运动学) |
| **绑定姿态** | bind pose (rest pose) | 网格和骨骼对齐、蒙皮关系建立时的姿态，通常是 T-pose 或 A-pose；这时所有蒙皮矩阵都是单位矩阵。 | [三维动画基础 · 3.4 绑定姿态和逆绑定矩阵](/deep-learning/3d-animation/#34-绑定姿态和逆绑定矩阵) |
| **逆绑定矩阵** | inverse bind matrix | 绑定姿态下关节全局变换的逆，把模型空间的顶点变到关节的局部坐标；蒙皮矩阵 M_j = G_j B_j⁻¹。 | [三维动画基础 · 3.4 绑定姿态和逆绑定矩阵](/deep-learning/3d-animation/#34-绑定姿态和逆绑定矩阵) |
| **蒙皮** | skinning | 按每个顶点的蒙皮权重，把骨骼的运动传给网格顶点。 | [三维动画基础 · 4. 线性混合蒙皮](/deep-learning/3d-animation/#4-线性混合蒙皮) |
| **线性混合蒙皮** | linear blend skinning (LBS) | 把各关节的蒙皮矩阵按权重加权求和后作用于顶点；简单快速，但关节处会塌陷、扭转时像糖纸。 | [三维动画基础 · 4.2 公式和推导](/deep-learning/3d-animation/#42-公式和推导)<br>另见 [三维动画基础 · 6.2 原因：旋转矩阵的线性组合不是旋转](/deep-learning/3d-animation/#62-原因旋转矩阵的线性组合不是旋转) |
| **蒙皮权重** | skin weights | 每个顶点对每个关节的影响力；非负、和为 1，通常每个顶点最多 4 个非零。 | [三维动画基础 · 4.3 权重的约束](/deep-learning/3d-animation/#43-权重的约束)<br>另见 [三维动画基础 · 5. 蒙皮权重从哪里来](/deep-learning/3d-animation/#5-蒙皮权重从哪里来) |
| **对偶四元数** | dual quaternion | q_r + ε q_d（ε² = 0）表示旋转加平移；加权求和再归一化仍是刚体变换，用于对偶四元数蒙皮（DQS）。 | [三维动画基础 · 6.3 对偶四元数](/deep-learning/3d-animation/#63-对偶四元数)<br>另见 [三维动画基础 · 6.4 对偶四元数蒙皮](/deep-learning/3d-animation/#64-对偶四元数蒙皮) |
| **blend shape** | blend shape (morph target) | 存一组顶点位移，按系数线性叠加到网格上；面部表情的标准做法。 | [三维动画基础 · 8.1 blend shape](/deep-learning/3d-animation/#81-blend-shape)<br>另见 [数字人基础 · 6.2 语义 blendshape 与 PCA 表情基](/deep-learning/talking-head-basics/#62-语义-blendshape-与-pca-表情基) |
| **SMPL** | Skinned Multi-Person Linear model | 可微的参数化人体模型：模板加形状和姿态 blend shape，再用 24 个关节的 LBS 摆姿态。 | [三维动画基础 · 8.3 SMPL：把它们串成一个可微的人体模型](/deep-learning/3d-animation/#83-smpl把它们串成一个可微的人体模型)<br>另见 [数字人基础 · 7.1 SMPL 回顾](/deep-learning/talking-head-basics/#71-smpl-回顾) |
| **逆向运动学** | inverse kinematics (IK) | 给定末端（手、脚）的目标位置，求关节角；两骨骼有解析解，一般的链用 CCD、FABRIK 或雅可比方法迭代。 | [三维动画基础 · 10. 逆向运动学](/deep-learning/3d-animation/#10-逆向运动学) |
| **FABRIK** | forward and backward reaching inverse kinematics | 交替从末端和根部沿连线放置关节位置的 IK 方法，快且稳定。 | [三维动画基础 · 10.4 FABRIK](/deep-learning/3d-animation/#104-fabrik) |
| **retargeting** | motion retargeting | 把为一副骨骼做的动作搬到另一副骨长、绑定姿态或关节轴不同的骨骼上。 | [三维动画基础 · 11. Retargeting](/deep-learning/3d-animation/#11-retargeting) |
| **BVH** | Biovision Hierarchy | 动作捕捉常用的文本格式：骨骼层级和偏移，加上每帧按声明顺序的欧拉角通道。 | [三维动画基础 · 12.1 BVH](/deep-learning/3d-animation/#121-bvh) |
| **新视角合成** | novel view synthesis | 由一组已知相机位姿的照片，渲染出从没拍过的视角下的图像。 | [NeRF](/deep-learning/nerf/)<br>另见 [三维基础 · 1.1 三维视觉里的几何问题](/deep-learning/3d-basics/#11-三维视觉里的几何问题) |
| **辐射场** | radiance field | 把空间位置和观察方向映射到密度和颜色的函数；NeRF 用 MLP 表示它。 | [NeRF · 3.1 输入和输出](/deep-learning/nerf/#31-输入和输出) |
| **体渲染** | volume rendering | 沿射线按透射率和密度对颜色加权积分；离散后就是从前往后的 alpha 合成。 | [NeRF · 4. 体渲染](/deep-learning/nerf/#4-体渲染) |
| **透射率** | transmittance | 光沿射线走到某处还没被挡住的概率，等于负的光学厚度的指数。 | [NeRF · 4.1 密度和透射率](/deep-learning/nerf/#41-密度和透射率) |
| **alpha 合成** | alpha compositing | 按不透明度把半透明图层从前往后叠加：每层贡献 Tα c，透射率乘以 1−α。 | [NeRF · 4.4 权重和 alpha 合成](/deep-learning/nerf/#44-权重和-alpha-合成) |
| **频谱偏置** | spectral bias | 梯度下降训练的网络先学低频、难学高频；直接输入坐标的 MLP 因此学不出细节。 | [NeRF · 5.1 MLP 学不到高频](/deep-learning/nerf/#51-mlp-学不到高频) |
| **傅里叶特征** | Fourier features | 把坐标映射到多个频率的 sin、cos 再输入 MLP；NeRF 的位置编码是它的一种。 | [NeRF · 5.2 编码公式](/deep-learning/nerf/#52-编码公式) |
| **分层采样** | stratified sampling | 把区间等分成若干段、每段随机取一个点，比纯随机采样方差小。 | [NeRF · 6.1 分层采样](/deep-learning/nerf/#61-分层采样) |
| **逆变换采样** | inverse transform sampling | 把均匀随机数代入目标分布 CDF 的逆函数，得到服从该分布的样本。 | [NeRF · 6.2 粗到细：逆 CDF 采样](/deep-learning/nerf/#62-粗到细逆-cdf-采样) |
| **三线性插值** | trilinear interpolation | 用一个点所在格子的 8 个顶点的值按距离加权；格点上精确、处处连续，一个点只给 8 个顶点梯度。 | [显式与混合表示 · 3.1 三线性插值](/deep-learning/triplane/#31-三线性插值) |
| **总变差正则** | total variation (TV) regularization | 惩罚网格上相邻格点的差，鼓励平滑、抑制噪声和漂浮物。 | [显式与混合表示 · 3.3 Plenoxels：没有神经网络的辐射场](/deep-learning/triplane/#33-plenoxels没有神经网络的辐射场) |
| **多分辨率哈希编码** | multiresolution hash encoding | 多层几何增长的网格，细层格点经空间哈希共享一张固定大小的特征表，插值拼接后送入小 MLP（Instant-NGP）。 | [显式与混合表示 · 4. 多分辨率哈希编码（Instant-NGP）](/deep-learning/triplane/#4-多分辨率哈希编码instant-ngp) |
| **占据网格** | occupancy grid | 一个粗分辨率的位图，标记哪些格子可能有东西；沿射线采样时跳过空格子。 | [显式与混合表示 · 4.6 实用细节](/deep-learning/triplane/#46-实用细节) |
| **CP 分解** | CANDECOMP/PARAFAC decomposition | 把张量写成若干个向量外积（秩一张量）之和，三维时存储 O(N)。 | [显式与混合表示 · 5.1 CP 分解](/deep-learning/triplane/#51-cp-分解) |
| **VM 分解** | vector-matrix decomposition | TensoRF 提出的分解：每个分量是一个向量和一个平面上的矩阵的外积，存储 O(N²)。 | [显式与混合表示 · 5.2 VM 分解](/deep-learning/triplane/#52-vm-分解) |
| **Triplane** | tri-plane representation | 把三维场景存成 XY、XZ、YZ 三个特征平面，点投影到三个平面上取样、融合后用小 MLP 解码。 | [显式与混合表示 · 6.1 三个平面和投影取样](/deep-learning/triplane/#61-三个平面和投影取样) |
| **K-Planes** |  | 用每对坐标一个平面（4D 时 6 个）表示场景，特征逐元素相乘，可表示动态场景。 | [显式与混合表示 · 6.5 K-Planes：加上时间](/deep-learning/triplane/#65-k-planes加上时间) |
| **LRM** | large reconstruction model | 用 Transformer 从一张图片直接输出 Triplane NeRF 的前馈重建模型。 | [显式与混合表示 · 6.6 前馈重建和生成里的 Triplane](/deep-learning/triplane/#66-前馈重建和生成里的-triplane) |
| **3D Gaussian Splatting** |  | 用大量带颜色和不透明度的三维高斯表示场景，投影成二维高斯后按深度排序做 alpha 合成；可微，能实时光栅化。 | [3D Gaussian Splatting](/deep-learning/3dgs/) |
| **球谐函数** | spherical harmonics | 单位球面上的一组正交基，相当于球面上的傅里叶级数；3DGS 和 Plenoxels 用低阶球谐系数表示随视角变化的颜色。 | [3D Gaussian Splatting · 3.4 球谐函数表示颜色](/deep-learning/3dgs/#34-球谐函数表示颜色)<br>另见 [显式与混合表示 · 3.3 Plenoxels：没有神经网络的辐射场](/deep-learning/triplane/#33-plenoxels没有神经网络的辐射场) |
| **EWA splatting** | elliptical weighted average splatting | 把三维高斯核经过透视投影的局部线性近似变成屏幕上的二维高斯，Σ' = J W Σ Wᵀ Jᵀ，再加一个低通滤波。 | [3D Gaussian Splatting · 4.3 二维协方差](/deep-learning/3dgs/#43-二维协方差) |
| **分块光栅化** | tile-based rasterization | 把图像切成 16×16 的图块，高斯按覆盖的图块复制、按“图块编号加深度”的键一次排序，每个图块交给一个线程块。 | [3D Gaussian Splatting · 5.2 分块光栅化](/deep-learning/3dgs/#52-分块光栅化) |
| **自适应密度控制** | adaptive density control | 3DGS 训练中按视图空间位置梯度克隆小高斯、分裂大高斯，剪掉几乎透明的，并周期性重置不透明度。 | [3D Gaussian Splatting · 6.3 自适应密度控制](/deep-learning/3dgs/#63-自适应密度控制) |
| **SDS** | score distillation sampling | 把渲染图加噪交给冻结的二维扩散模型，用预测噪声减去注入噪声作为渲染图的梯度来优化三维参数；等价于一个反向 KL 的梯度，会塌缩到峰值。 | [三维生成全景 · 3.2 SDS 的推导](/deep-learning/3dgen-overview/#32-sds-的推导)<br>另见 [三维生成全景 · 3.3 SDS 在优化什么：一个反向 KL](/deep-learning/3dgen-overview/#33-sds-在优化什么一个反向-kl) |
| **VSD** | variational score distillation | 把三维参数看成分布、用一组粒子表示，以预训练模型和拟合当前粒子分布的 LoRA 的噪声预测之差更新粒子；SDS 是它只有一个点的特例。 | [三维生成全景 · 3.8 VSD：把三维参数看成一个分布](/deep-learning/3dgen-overview/#38-vsd把三维参数看成一个分布) |
| **Janus 问题** | Janus problem | 用二维先验优化三维物体时，各视角都被推向最典型的正面，背面也长出一张脸。 | [三维生成全景 · 3.6 Janus 问题](/deep-learning/3dgen-overview/#36-janus-问题) |
| **多视角扩散** | multi-view diffusion | 在三维数据的渲染图上微调二维扩散模型，以相机为条件，一次生成同一物体的多个互相一致的视角。 | [三维生成全景 · 4. 路线二：多视角扩散](/deep-learning/3dgen-overview/#4-路线二多视角扩散) |
| **前馈重建** | feed-forward reconstruction | 训练一个大网络，一次前向直接从一张或几张图像输出三维表示，不需要逐个物体优化。 | [三维生成全景 · 5. 路线三：前馈重建](/deep-learning/3dgen-overview/#5-路线三前馈重建) |
| **FlexiCubes** |  | 可微的等值面提取方法：在 Dual Marching Cubes 上给每个格子加插值、顶点和切分权重，从网格上的 SDF 得到 mesh，能直接光栅化并对顶点求梯度。 | [从 mesh 到训练数据，再从场回到 mesh · 5.7 FlexiCubes](/deep-learning/3dgen-mesh/#57-flexicubes)<br>另见 [三维生成全景 · 5.2 InstantMesh：Zero123++ 加 FlexiCubes](/deep-learning/3dgen-overview/#52-instantmeshzero123-加-flexicubes) |
| **SDF** | signed distance function | 空间中每个点到表面的距离，物体里面取负号；梯度的模长为 1，在表面上就是法线，零等值面是表面。 | [从 mesh 到训练数据，再从场回到 mesh · 3.4 SDF 和 TSDF](/deep-learning/3dgen-mesh/#34-sdf-和-tsdf) |
| **TSDF** | truncated signed distance function | 截断到一个小范围内的 SDF：表面附近是精确距离，远处只剩内外信息。 | [从 mesh 到训练数据，再从场回到 mesh · 3.4 SDF 和 TSDF](/deep-learning/3dgen-mesh/#34-sdf-和-tsdf) |
| **UDF** | unsigned distance function | 只算到表面的距离、不分内外的距离场，对任何 mesh 都有定义，但零点处没有符号变化，难以直接提取表面。 | [从 mesh 到训练数据，再从场回到 mesh · 3.5 UDF](/deep-learning/3dgen-mesh/#35-udf) |
| **watertight** | watertight mesh | 表面没有洞、能分出明确内外的 mesh；SDF 和 occupancy 都需要封闭的数据。 | [从 mesh 到训练数据，再从场回到 mesh · 1.2 什么样的 mesh 算好](/deep-learning/3dgen-mesh/#12-什么样的-mesh-算好)<br>另见 [从 mesh 到训练数据，再从场回到 mesh · 4.3 封闭化：UDF 减偏移](/deep-learning/3dgen-mesh/#43-封闭化udf-减偏移) |
| **Marching Cubes** |  | 按每个格子 8 个角点的符号查表、在网格边上线性插值放顶点，从网格上的场值得到封闭的三角形 mesh；不对齐网格的棱角会被磨圆。 | [从 mesh 到训练数据，再从场回到 mesh · 5.2 Marching Cubes](/deep-learning/3dgen-mesh/#52-marching-cubes) |
| **Dual Contouring** |  | 每个和表面相交的格子放一个顶点，位置由交点和法线组成的 QEF 决定，再把相交边周围的顶点连成四边形；能保留尖锐的棱角。 | [从 mesh 到训练数据，再从场回到 mesh · 5.4 Dual Contouring 和 QEF](/deep-learning/3dgen-mesh/#54-dual-contouring-和-qef) |
| **QEF** | quadratic error function | 点到一组切平面距离的平方和；Dual Contouring 用它放顶点，秩 1、2、3 分别对应平面、棱和角。 | [从 mesh 到训练数据，再从场回到 mesh · 5.4 Dual Contouring 和 QEF](/deep-learning/3dgen-mesh/#54-dual-contouring-和-qef) |
| **DMTet** | Deep Marching Tetrahedra | 可形变的四面体网格加 Marching Tetrahedra：没有歧义、顶点对 SDF 可微，用于从 SDF 可微地得到 mesh。 | [从 mesh 到训练数据，再从场回到 mesh · 5.6 可微的表面提取：DMTet](/deep-learning/3dgen-mesh/#56-可微的表面提取dmtet) |
| **O-Voxel** |  | TRELLIS.2 的稀疏体素表示：每个体素存对偶顶点、边相交标志和材质，直接从 mesh 计算，不经过任何场，能表示开放曲面。 | [从 mesh 到训练数据，再从场回到 mesh · 7.5 O-Voxel：Flexible Dual Grid](/deep-learning/3dgen-mesh/#75-o-voxelflexible-dual-grid) |
| **原生 3D latent** | native 3D latent | 用三维 VAE 把形状（和外观）压成 latent，再在 latent 上直接训练扩散或 flow matching 模型的三维生成方式。 | [三维生成全景 · 6.1 两阶段管线的天花板](/deep-learning/3dgen-overview/#61-两阶段管线的天花板) |
| **vecset** | vector set latent | 把形状编码成一组不带空间坐标的 latent 向量，查询点对它做交叉注意力得到 occupancy 或 SDF；可以看成去掉锚点坐标的核回归。 | [Vecset 路线 · 3.3 去掉坐标：交叉注意力](/deep-learning/3dgen-vecset/#33-去掉坐标交叉注意力)<br>另见 [三维生成全景 · 6.2 Vecset 和稀疏体素](/deep-learning/3dgen-overview/#62-vecset-和稀疏体素) |
| **最远点采样** | farthest point sampling | 每次选离已选点集最远的点，选出的点在表面上分布均匀；vecset 编码器用它从点云里选查询。 | [Vecset 路线 · 4.3 编码器：谁当查询](/deep-learning/3dgen-vecset/#43-编码器谁当查询)<br>另见 [从 mesh 到训练数据，再从场回到 mesh · 4.4 表面采样：VAE 的输入](/deep-learning/3dgen-mesh/#44-表面采样vae-的输入) |
| **MMDiT** | multimodal diffusion transformer | SD3 和 FLUX 的 DiT 结构：两种 token 各用一套权重、在注意力里拼接（双流），之后拼成一个序列共用权重（单流）。 | [Vecset 路线 · 5.3 MMDiT：双流和单流](/deep-learning/3dgen-vecset/#53-mmdit双流和单流) |
| **DINOv2** |  | 自监督训练的 ViT，patch 特征保留局部的几何和结构，三维生成模型常用它编码条件图像。 | [ViT 与 CLIP · 6.4 DINOv2：通用的冻结特征](/deep-learning/vit-clip/#64-dinov2通用的冻结特征)<br>另见 [Vecset 路线 · 5.5 图像条件：DINOv2 和 CLIP](/deep-learning/3dgen-vecset/#55-图像条件dinov2-和-clip) |
| **VoxSet** |  | LATTICE 的表示：vecset 的 latent 锚定在粗体素的中心上，token 有位置，可以加 RoPE、测试时加 token。 | [Vecset 路线 · 7.3 LATTICE 的 VoxSet](/deep-learning/3dgen-vecset/#73-lattice-的-voxset) |
| **稀疏张量** | sparse tensor | 只存表面经过的体素：一张坐标表加一张特征表；三维表面上的活跃体素数按分辨率的平方增长。 | [稀疏体素路线 · 3.1 稀疏张量：坐标加特征](/deep-learning/3dgen-sparse/#31-稀疏张量坐标加特征) |
| **子流形稀疏卷积** | submanifold sparse convolution | 只在活跃位置上输出、只累加活跃邻居的卷积，不会让稀疏集合膨胀。 | [稀疏体素路线 · 3.2 子流形稀疏卷积](/deep-learning/3dgen-sparse/#32-子流形稀疏卷积) |
| **space-to-channel** |  | 把 2×2×2 个相邻体素的特征拼成一个 token 的通道，token 数减到约 1/4（表面上），用于压缩稀疏体素的 token。 | [稀疏体素路线 · 3.5 space-to-channel：把空间换成通道](/deep-learning/3dgen-sparse/#35-space-to-channel把空间换成通道) |
| **SLAT** | structured latent | TRELLIS 的表示：64³ 网格上的活跃体素，每个体素带一个局部 latent，可解码成高斯、辐射场或 mesh。 | [稀疏体素路线 · 4.1 SLAT：稀疏体素上的结构化 latent](/deep-learning/3dgen-sparse/#41-slat稀疏体素上的结构化-latent) |
| **SC-VAE** | sparse compression VAE | TRELLIS.2 的全稀疏卷积 VAE：逐级下采样并用 space-to-channel 打包，把 1024³ 的 O-Voxel 压到 64³ 左右的稀疏 latent。 | [稀疏体素路线 · 5.3 SC-VAE：全稀疏卷积的压缩](/deep-learning/3dgen-sparse/#53-sc-vae全稀疏卷积的压缩) |
| **UV 展开** | UV unwrapping | 把三维表面切开、摊平到二维的 [0,1]² 里，每个三角形的每个角得到一个 UV 坐标，贴图按 UV 贴回表面。 | [UV 和贴图 · 3.1 每个角一个 UV：接缝和顶点拆分](/deep-learning/uv-texture/#31-每个角一个-uv接缝和顶点拆分)<br>另见 [多视角贴图 · 3.1 UV 展开和接缝](/deep-learning/3dgen-texture-mv/#31-uv-展开和接缝) |
| **接缝** | seam | UV 展开时切开的边：同一条三维边在贴图里出现两次，两侧的 texel 不相邻，容易出现颜色断裂；顶点在接缝处要拆分。 | [UV 和贴图 · 3.1 每个角一个 UV：接缝和顶点拆分](/deep-learning/uv-texture/#31-每个角一个-uv接缝和顶点拆分)<br>另见 [多视角贴图 · 3.1 UV 展开和接缝](/deep-learning/3dgen-texture-mv/#31-uv-展开和接缝) |
| **texel** | texture element | 贴图上的一个像素；它对应表面上的一小块区域。 | [UV 和贴图 · 3.4 texel 密度](/deep-learning/uv-texture/#34-texel-密度)<br>另见 [多视角贴图 · 3.1 UV 展开和接缝](/deep-learning/3dgen-texture-mv/#31-uv-展开和接缝) |
| **烘焙** | baking | 把某种来源（三维颜色场、顶点色、点云、高模、多视角图像）的信息写进贴图：每个 texel 找到对应的表面点，再查询来源。 | [UV 和贴图 · 6.1 通用流程](/deep-learning/uv-texture/#61-通用流程)<br>另见 [多视角贴图 · 3.3 反投影：从图像写回贴图](/deep-learning/3dgen-texture-mv/#33-反投影从图像写回贴图) |
| **LSCM** | least squares conformal maps | 按面积加权最小化每个三角形违反 Cauchy-Riemann 方程的平方误差，固定两点后解一个稀疏线性方程组得到 UV；保角，面积失真可能大。 | [UV 和贴图 · 4.2 LSCM：最小二乘共形映射](/deep-learning/uv-texture/#42-lscm最小二乘共形映射) |
| **图块** | UV chart / island | UV 里连在一起的一块三角形；所有图块打包进一张图就是图集。 | [UV 和贴图 · 4.4 接缝和图块：在哪里切](/deep-learning/uv-texture/#44-接缝和图块在哪里切) |
| **扩边** | dilation / edge padding | 烘焙后把每个图块的颜色向外扩几个 texel，避免双线性插值、mipmap 和压缩把背景色带进图块；扩 2^L 个 texel 保护前 L 级 mipmap。 | [UV 和贴图 · 5.2 padding（gutter）和 mipmap](/deep-learning/uv-texture/#52-paddinggutter和-mipmap) |
| **mipmap** |  | 贴图的多级缩小版本，第 L 级每边缩小 2^L 倍，远处的表面用低级别采样。 | [UV 和贴图 · 5.2 padding（gutter）和 mipmap](/deep-learning/uv-texture/#52-paddinggutter和-mipmap) |
| **法线贴图** | normal map | 把高模的表面法线烘焙进低模的贴图，渲染时代替插值法线，让平的几何表现出凹凸。 | [UV 和贴图 · 6.3 从高模到低模：法线贴图](/deep-learning/uv-texture/#63-从高模到低模法线贴图) |
| **切线空间** | tangent space | 由法线、沿 u 的切线、沿 v 的副切线组成的局部坐标系；切线空间法线贴图的切线计算要和渲染器一致（MikkTSpace）。 | [UV 和贴图 · 6.4 切线空间](/deep-learning/uv-texture/#64-切线空间) |
| **CCM** | canonical coordinate map | 每个像素存它对应的表面点在物体坐标系下的三维坐标，与视角无关，作多视角贴图模型的几何条件。 | [多视角贴图 · 3.6 几何条件图](/deep-learning/3dgen-texture-mv/#36-几何条件图) |
| **PBR** | physically based rendering | 按物理规律计算表面反射的渲染方式；材质用 base color、metallic、roughness 描述，渲染器在任何光照下重新计算颜色。 | [PBR 材质 · 1.2 PBR 是什么，为什么是标准](/deep-learning/3dgen-pbr/#12-pbr-是什么为什么是标准) |
| **BRDF** | bidirectional reflectance distribution function | 从一个方向来的光有多少被反射到另一个方向；PBR 里写成 Lambert 漫反射加微表面镜面反射。 | [PBR 材质 · 3.2 BRDF：漫反射加镜面反射](/deep-learning/3dgen-pbr/#32-brdf漫反射加镜面反射) |
| **GGX** | Trowbridge-Reitz distribution | 微表面的法线分布函数，α = roughness²；光滑时峰又高又窄，形成小而亮的高光。 | [PBR 材质 · 3.3 法线分布 D：GGX](/deep-learning/3dgen-pbr/#33-法线分布-dggx) |
| **金属度-粗糙度工作流** | metallic-roughness workflow | glTF 的材质参数化：base color、metallic、roughness；metallic 把 F0 从 0.04 换成 base color 并关掉漫反射。 | [PBR 材质 · 3.6 金属度-粗糙度工作流](/deep-learning/3dgen-pbr/#36-金属度-粗糙度工作流) |
| **去光照** | delighting | 从带光照的图像里恢复物体本身的颜色；是病态问题，高光和金属处尤其困难。 | [PBR 材质 · 4.1 分解是病态的](/deep-learning/3dgen-pbr/#41-分解是病态的) |
| **Objaverse** |  | 最大的公开三维资产数据集（约 82 万个，XL 版约 1000 万个），质量参差，需要清洗。 | [三维生成全景 · 7.1 数据：Objaverse 和清洗](/deep-learning/3dgen-overview/#71-数据objaverse-和清洗) |
| **自回归 mesh** | autoregressive mesh generation | 把 mesh 量化、按固定规则排序后写成 token 序列，用 GPT 式模型逐个生成面；面数少、布线规整。 | [可用资产 · 3.1 把 mesh 写成序列](/deep-learning/3dgen-assets/#31-把-mesh-写成序列) |
| **重拓扑** | retopology | 保持形状、重新生成面数更少、布线沿结构走的 mesh；自回归 mesh 模型以点云为条件时就是一个学出来的重拓扑器。 | [可用资产 · 3.2 训练和条件](/deep-learning/3dgen-assets/#32-训练和条件) |
| **块坐标** | blocked coordinates | BPT 的写法：按中心顶点分块写面，每个顶点写成（块编号，块内偏移），块编号重复时省掉；每面约 2.3 个 token。 | [可用资产 · 3.4 压缩序列：共享顶点和分块](/deep-learning/3dgen-assets/#34-压缩序列共享顶点和分块) |
| **滑动窗口生成** | truncated training / sliding-window inference | 训练时只截取固定长度的一段序列，推理时只看最近一段继续生成；Meshtron 等用它生成几万面的 mesh。 | [可用资产 · 3.5 长序列：hourglass 和截断训练](/deep-learning/3dgen-assets/#35-长序列hourglass-和截断训练) |
| **Chamfer 距离** | Chamfer distance | 两个点集互相找最近点、取平均距离；对整体偏差敏感，对漏掉的小部件不敏感。 | [可用资产 · 2. 符号约定](/deep-learning/3dgen-assets/#2-符号约定) |
| **Hausdorff 距离** | Hausdorff distance | 两个点集最近点距离的最大值；衡量最差的地方差多少，对漏掉的部件和多余碎片敏感。 | [可用资产 · 2. 符号约定](/deep-learning/3dgen-assets/#2-符号约定) |
| **部件分割** | part segmentation | 把三维模型的表面按部件分组；可提示的模型（如 P3-SAM）用一个点或一个框指定部件，再由生成模型补全被遮挡的部分。 | [可用资产 · 4.1 两类任务](/deep-learning/3dgen-assets/#41-两类任务) |
| **自动绑定** | auto rigging | 自动为 mesh 生成骨架（关节和父子关系）和蒙皮权重；新方法把骨架写成序列自回归生成。 | [可用资产 · 6.1 绑定要输出什么](/deep-learning/3dgen-assets/#61-绑定要输出什么) |

## 音频与语音

| 术语 | 英文 | 是什么 | 详细讲解 |
|---|---|---|---|
| **STFT** | short-time Fourier transform | 把波形分成重叠的短帧、加窗后逐帧做傅里叶变换，得到随时间变化的频谱。 | [音频驱动与口型同步 · 3.2 频谱与短时傅里叶变换（STFT）](/deep-learning/audio-driven-lipsync/#32-频谱与短时傅里叶变换stft) |
| **mel 谱** | mel spectrogram | 用 mel 刻度上等间隔的三角滤波器组汇总功率谱再取对数，低频分得细、高频分得粗，接近人耳的感知。 | [音频驱动与口型同步 · 3.3 mel 谱与 log-mel](/deep-learning/audio-driven-lipsync/#33-mel-谱与-log-mel) |
| **音素** | phoneme | 能区分意义的最小语音单位。 | [音频驱动与口型同步 · 3.4 音素、视素与协同发音](/deep-learning/audio-driven-lipsync/#34-音素视素与协同发音) |
| **视素** | viseme | 嘴型上能区分的类别；几个音素可以对应同一个视素，如 /p/ /b/ /m/ 都是双唇闭合。 | [音频驱动与口型同步 · 3.4 音素、视素与协同发音](/deep-learning/audio-driven-lipsync/#34-音素视素与协同发音) |

## 视频与数字人

| 术语 | 英文 | 是什么 | 详细讲解 |
|---|---|---|---|
| **光流** | optical flow | 相邻两帧之间每个像素的二维位移场；经典方法由亮度恒定假设推出约束方程 I_x u + I_y v + I_t = 0。 | [视频生成基础 · 3.3 光流与亮度恒定假设](/deep-learning/video-diffusion-basics/#33-光流与亮度恒定假设) |
| **孔径问题** | aperture problem | 单个像素的光流约束只有一个方程，只能确定沿梯度方向的法向光流，需要窗口或平滑假设补足。 | [视频生成基础 · 3.4 孔径问题](/deep-learning/video-diffusion-basics/#34-孔径问题) |
| **warp 误差** | warping error | 按光流把下一帧对齐回当前帧后的残差，扣掉运动后度量闪烁。 | [视频生成基础 · 3.5 用光流做 warp，衡量时间一致性](/deep-learning/video-diffusion-basics/#35-用光流做-warp衡量时间一致性) |
| **(2+1)D 卷积** | (2+1)D convolution | 把 3D 卷积拆成逐帧 2D 空间卷积加逐位置 1D 时间卷积，空间部分可复用预训练图像权重。 | [视频生成基础 · 4.2 (2+1)D 分解](/deep-learning/video-diffusion-basics/#42-21d-分解) |
| **时间注意力** | temporal attention | 把空间位置并进 batch，只沿时间轴做自注意力，让同一位置的各帧交换信息。 | [视频生成基础 · 4.4 时空分解注意力与全 3D 注意力](/deep-learning/video-diffusion-basics/#44-时空分解注意力与全-3d-注意力) |
| **时空分解注意力** | factorized space-time attention | 把一层时空注意力拆成空间注意力和时间注意力，计算量约为全 3D 注意力的 1/T。 | [视频生成基础 · 4.4 时空分解注意力与全 3D 注意力](/deep-learning/video-diffusion-basics/#44-时空分解注意力与全-3d-注意力) |
| **运动模块** | motion module | 插进冻结图像扩散模型的时间注意力层，只在视频上训练，负责帧与帧之间怎样运动（AnimateDiff）。 | [视频生成基础 · 5.3 AnimateDiff：给冻结的图像模型插运动模块](/deep-learning/video-diffusion-basics/#53-animatediff给冻结的图像模型插运动模块)<br>另见 [LoRA · 9.1 AnimateDiff：让已有的图像 LoRA 直接动起来](/deep-learning/lora/#91-animatediff让已有的图像-lora-直接动起来) |
| **FVD** | Fréchet video distance | 用 I3D 视频特征计算的 Fréchet 距离，是 FID 在视频上的推广，偏重单帧画质。 | [视频生成基础 · 7.1 FVD](/deep-learning/video-diffusion-basics/#71-fvd) |
| **VBench** |  | 把视频生成质量拆成一致性、运动、画质、条件符合度等 16 个维度分别打分的评测集。 | [视频生成基础 · 7.4 VBench](/deep-learning/video-diffusion-basics/#74-vbench) |
| **人脸关键点** | facial landmarks | 人脸上固定语义位置的二维点（常用 68 点或 MediaPipe 的 478 点），用于对齐、拟合三维模型和评测。 | [数字人基础 · 3.2 人脸关键点：68 点和 478 点](/deep-learning/talking-head-basics/#32-人脸关键点68-点和-478-点) |
| **人脸对齐** | face alignment | 用最小二乘相似变换把检测到的关键点贴到标准模板上，二维时有闭式解。 | [数字人基础 · 3.3 二维相似变换对齐](/deep-learning/talking-head-basics/#33-二维相似变换对齐) |
| **3DMM** | 3D morphable model | 把稠密对应的人脸网格写成平均形状加 PCA 身份基和表情基的线性组合，系数服从按特征值缩放的高斯先验。 | [数字人基础 · 4.3 为什么是 PCA：基底与系数的分布](/deep-learning/talking-head-basics/#43-为什么是-pca基底与系数的分布) |
| **弱透视投影** | weak perspective projection | 所有点共用一个平均深度，把透视除法换成统一尺度，投影对顶点变成线性。 | [数字人基础 · 4.4 投影模型：弱透视相机](/deep-learning/talking-head-basics/#44-投影模型弱透视相机) |
| **FLAME** | Faces Learned with an Articulated Model and Expressions | 5023 个顶点的头部模型：模板加形状、表情和姿态修正位移，再用颈、下颌、双眼 4 个关节的 LBS 摆姿态。 | [数字人基础 · 5.1 公式与组成](/deep-learning/talking-head-basics/#51-公式与组成) |
| **SMPLify** |  | 把 SMPL 拟合到二维关节的优化方法：鲁棒重投影项加姿态、关节角、穿插和形状先验。 | [数字人基础 · 7.2 SMPLify：把 SMPL 拟合到二维关键点](/deep-learning/talking-head-basics/#72-smplify把-smpl-拟合到二维关键点) |
| **Wav2Lip** |  | 遮住下半脸、用冻结的 SyncNet 口型同步专家做损失的 GAN 口型修复方法。 | [数字人基础 · 8.1 GAN 时代的口型修复：Wav2Lip](/deep-learning/talking-head-basics/#81-gan-时代的口型修复wav2lip) |
| **CSIM** | cosine similarity of identity embeddings | 参考脸与生成脸的 ArcFace 嵌入的余弦相似度，用来衡量身份保持。 | [数字人基础 · 9.2 身份：CSIM](/deep-learning/talking-head-basics/#92-身份csim) |

## 训练与推理工程

| 术语 | 英文 | 是什么 | 详细讲解 |
|---|---|---|---|
| **混合精度** | mixed precision | 用 16 位浮点计算、32 位保存权重，省显存、提速度。 | [大规模训练 · 3.2 混合精度](/deep-learning/large-scale-training/#32-混合精度) |
| **梯度累积** | gradient accumulation | 多个小 batch 的梯度相加再更新一次，模拟大 batch。 | [大规模训练 · 3.3 梯度累积](/deep-learning/large-scale-training/#33-梯度累积)<br>另见 [GPT-2 从零实现 · 9.2 完整的训练循环](/deep-learning/gpt2-from-scratch/#92-完整的训练循环) |
| **激活重计算** | activation checkpointing | 反向时重新算一遍前向的激活，用时间换显存。 | [大规模训练 · 3.4 激活重计算](/deep-learning/large-scale-training/#34-激活重计算) |
| **all-reduce** |  | 所有卡的数据求和后每张卡都拿到结果的集合通信。 | [大规模训练 · 4.1 集合通信](/deep-learning/large-scale-training/#41-集合通信) |
| **DDP** | Distributed Data Parallel | 每张卡一份完整模型、各算一部分数据，梯度 all-reduce。 | [大规模训练 · 5. 数据并行（DDP）](/deep-learning/large-scale-training/#5-数据并行ddp) |
| **FSDP** | Fully Sharded Data Parallel | 把参数、梯度和优化器状态切到多张卡上的数据并行。 | [大规模训练 · 6. ZeRO 和 FSDP：把模型状态切开](/deep-learning/large-scale-training/#6-zero-和-fsdp把模型状态切开) |
| **张量并行** | tensor parallelism | 把一层的矩阵切到多张卡上。 | [大规模训练 · 7. 张量并行](/deep-learning/large-scale-training/#7-张量并行) |
| **流水线并行** | pipeline parallelism | 把不同的层放到不同的卡上。 | [大规模训练 · 8. 流水线并行](/deep-learning/large-scale-training/#8-流水线并行) |
| **KV Cache** | key-value cache | 生成时缓存已算过的 K、V，每步只算新 token。 | [高效推理 · 3. KV Cache](/deep-learning/efficient-inference/#3-kv-cache)<br>另见 [从 GPT-2 到 Llama · 7.1 KV Cache：生成时不重复计算](/deep-learning/gpt2-to-llama/#71-kv-cache生成时不重复计算) |
| **prefill** |  | 生成的两个阶段：prefill 一次处理整个提示，decode 每步生成一个 token。 | [高效推理 · 3.1 为什么要缓存](/deep-learning/efficient-inference/#31-为什么要缓存)<br>另见 [从 GPT-2 到 Llama · 7.1 KV Cache：生成时不重复计算](/deep-learning/gpt2-to-llama/#71-kv-cache生成时不重复计算) |
| **FlashAttention** |  | 分块计算注意力、不把 T×T 矩阵写回显存的算法。 | [高效推理 · 4. FlashAttention](/deep-learning/efficient-inference/#4-flashattention) |
| **连续批处理** | continuous batching | 每生成一步就把完成的请求换成新请求，让 GPU 始终满载。 | [高效推理 · 5.2 静态批处理和连续批处理](/deep-learning/efficient-inference/#52-静态批处理和连续批处理) |
| **PagedAttention** |  | 像操作系统分页一样管理 KV Cache 的显存。 | [高效推理 · 5.3 PagedAttention](/deep-learning/efficient-inference/#53-pagedattention) |
| **量化** | quantization | 用更少比特表示权重或激活，省显存、提速度。 | [高效推理 · 6. 量化](/deep-learning/efficient-inference/#6-量化) |
| **投机解码** | speculative decoding | 小模型先猜几个 token，大模型一次验证，输出分布不变。 | [高效推理 · 7. 投机解码](/deep-learning/efficient-inference/#7-投机解码) |
| **QAT** | quantization-aware training | 训练时模拟量化误差，让模型适应低比特。 | [实时视频扩散的关键技术 · 8.1 4-bit 量化感知训练（QAT）](/deep-learning/fast-video-diffusion/#81-4-bit-量化感知训练qat) |

<!-- glossary:end -->

本页由 `code/tools/build_glossary.py` 根据 `_data/glossary.yml` 生成，新增术语时修改 yml 后重新生成。
