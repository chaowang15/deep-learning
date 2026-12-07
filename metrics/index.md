---
date: 2026-11-29 15:54:00 -0800
updated: 2026-12-07 14:25:00 -0800
tags: [GAN, Diffusion, Evaluation]
keywords: >-
  evaluation of generative models, Inception Score, IS, Frechet Inception Distance, FID, Kernel Inception Distance, KID, MMD, maximum mean discrepancy, polynomial kernel, precision and recall, improved precision and recall, k-nearest neighbours, density and coverage, CLIP score, CLIPScore, Inception-v3, pool3 features, 2-Wasserstein distance, sample-size bias, FID-50k, clean-fid, mode collapse, memorization, truncation trick, classifier-free guidance, FVD, LPIPS, DINOv2, FashionMNIST, PyTorch.
summary: >-
  生成模型没有“标准答案”，只能比较生成样本和真实数据这两堆样本。本文讲清楚最常用的几个指标：IS、FID、KID、精确率与召回率、CLIP score，各自量的是什么、公式怎么来、代码怎么写、在什么情况下会给出误导的结论。实验在 FashionMNIST 上用加噪、模糊、丢类别、只有 50 张不同的图等可控的“假生成器”，看每个指标能发现什么问题、发现不了什么问题，以及 FID 怎样随样本数变化。
layout: note
title: "生成模型的评测：FID、IS 与精确率召回率"
description: "How generative models are evaluated: Inception Score, FID, KID, improved precision and recall, and CLIP score, with derivations, code, and pitfalls. Controlled fake generators on FashionMNIST (noise, blur, dropped classes, 50 distinct images) show what each metric catches and misses, and how FID depends on the number of samples."
---

<style>
.lm-fig{margin:1.4em 0}
.lm-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.lm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.lm-fig svg .sm{font-size:11px;fill:#667085}
.lm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 生成模型的评测：FID、IS 与精确率召回率

前面的文章里，比较生成模型时经常出现一个数：FID。[GAN 篇](/deep-learning/generative-models-2-gan/)用它比较 GAN 的变体，[Latent Diffusion 篇](/deep-learning/latent-diffusion/)用它选下采样倍数，[DiT 篇](/deep-learning/dit/)用它画 scaling 曲线，[一致性模型篇](/deep-learning/consistency-models/)用它比较一步生成的质量。本文专门讲这些指标：它们量的是什么，公式怎么来，代码怎么写，以及在什么情况下会给出误导的结论。

| 指标 | 比较什么 | 越好 | 一句话 |
|---|---|---|---|
| IS（Inception Score） | 只看生成样本 | 越大越好 | 每张图类别明确、整体类别分布均匀 |
| FID（Fréchet Inception Distance） | 生成 vs 真实 | 越小越好 | 两堆特征各拟合一个高斯，算两个高斯的距离 |
| KID（Kernel Inception Distance） | 生成 vs 真实 | 越小越好（约 0 最好） | 用核函数比较两堆特征，估计量无偏 |
| 精确率 / 召回率 | 生成 vs 真实 | 都越大越好 | 分别量“像不像真的”和“覆盖了多少真实数据” |
| CLIP score | 生成图 vs 文本 | 越大越好 | 生成图和 prompt 在 CLIP 空间里的相似度 |

实验在 FashionMNIST 上进行。我们没有真的训练生成器，而是用真实图像造出几种“假生成器”：加噪声、模糊、只生成一半的类别、反复输出 50 张图。每种缺陷是什么事先知道，于是可以检查每个指标能不能发现它。全部实验在 CPU 上约 1 分钟。

## 参考资料

本文的公式和实现主要对照各指标的原论文；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] IS**：Tim Salimans et al. *Improved Techniques for Training GANs*. NeurIPS 2016. [arXiv:1606.03498](https://arxiv.org/abs/1606.03498)。第 4 节提出 Inception Score。
- <a id="ref-2"></a>**[2] FID**：Martin Heusel et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*. NeurIPS 2017. [arXiv:1706.08500](https://arxiv.org/abs/1706.08500)。提出 FID，并用加噪、模糊等退化检验它。
- <a id="ref-3"></a>**[3] KID**：Mikołaj Bińkowski et al. *Demystifying MMD GANs*. ICLR 2018. [arXiv:1801.01401](https://arxiv.org/abs/1801.01401)。提出 KID，指出 FID 的估计量有偏。
- <a id="ref-4"></a>**[4] 精确率与召回率**：Mehdi S. M. Sajjadi et al. *Assessing Generative Models via Precision and Recall*. NeurIPS 2018. [arXiv:1806.00035](https://arxiv.org/abs/1806.00035)。最早把生成模型的质量和多样性拆成两个数。
- <a id="ref-5"></a>**[5] 改进的精确率与召回率**：Tuomas Kynkäänniemi et al. *Improved Precision and Recall Metric for Assessing Generative Models*. NeurIPS 2019. [arXiv:1904.06991](https://arxiv.org/abs/1904.06991)。本文实现的 k 近邻版本。
- <a id="ref-6"></a>**[6] FID 的偏差**：Min Jin Chong, David Forsyth. *Effectively Unbiased FID and Inception Score and Where to Find Them*. CVPR 2020. [arXiv:1911.07023](https://arxiv.org/abs/1911.07023)。FID 随样本数 $$N$$ 约按 $$1/N$$ 变化。
- <a id="ref-7"></a>**[7] 预处理的影响（clean-fid）**：Gaurav Parmar et al. *On Aliased Resizing and Surprising Subtleties in GAN Evaluation*. CVPR 2022. [arXiv:2104.11222](https://arxiv.org/abs/2104.11222)。缩放方法、JPEG 压缩都会明显改变 FID。
- <a id="ref-8"></a>**[8] FID 和 ImageNet 类别**：Tuomas Kynkäänniemi et al. *The Role of ImageNet Classes in Fréchet Inception Distance*. ICLR 2023. [arXiv:2203.06026](https://arxiv.org/abs/2203.06026)。FID 可以在图像质量不变时被“刷低”。
- <a id="ref-9"></a>**[9] CLIP score**：Jack Hessel et al. *CLIPScore: A Reference-free Evaluation Metric for Image Captioning*. EMNLP 2021. [arXiv:2104.08718](https://arxiv.org/abs/2104.08718)。
- <a id="ref-10"></a>**[10] density 和 coverage**：Muhammad Ferjad Naeem et al. *Reliable Fidelity and Diversity Metrics for Generative Models*. ICML 2020. [arXiv:2002.09797](https://arxiv.org/abs/2002.09797)。修正精确率与召回率对离群点敏感的问题。
- <a id="ref-11"></a>**[11] 换特征提取器**：George Stein et al. *Exposing Flaws of Generative Model Evaluation Metrics and Their Unfair Treatment of Diffusion Models*. NeurIPS 2023. [arXiv:2306.04675](https://arxiv.org/abs/2306.04675)。和人的判断比较，建议用 DINOv2 特征代替 Inception。

阅读顺序：先读 [[2]](#ref-2) 了解 FID，再读 [[5]](#ref-5) 了解精确率与召回率；[[6]](#ref-6)、[[7]](#ref-7) 在需要自己算、报告 FID 时再看。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 为什么评测生成模型难；质量和多样性；图 1 的三种失败 |
| 2 | 符号约定 | 公式符号和代码变量对照 |
| 3 | 在特征空间里比较 | 为什么用 Inception 网络的特征，而不是像素 |
| 4 | Inception Score | 定义、实现、只看生成样本带来的问题 |
| 5 | FID | 两个高斯的 Fréchet 距离；样本数带来的偏差；预处理等易错点 |
| 6 | KID | 核函数上的无偏估计 |
| 7 | 精确率与召回率 | k 近邻球；把质量和多样性拆开；两者的权衡 |
| 8 | CLIP score | 文生图里的图文一致性 |
| 9 | 实验：FashionMNIST | 加噪、模糊、丢类别、50 张图，各指标的反应；样本数的影响 |
| 10 | 实际报告指标时 | 清单和其他指标 |
| 11–13 | 总结、自检、要点回顾 | |

### 前置知识

- **期望、协方差和高斯分布**：见[数学基础第 4 节](/deep-learning/math-foundation/#4-期望方差与协方差)和[第 5 节](/deep-learning/math-foundation/#5-高斯分布)。
- **KL 散度**：见[数学基础第 7.2 节](/deep-learning/math-foundation/#72-kl-散度)。
- **softmax 和分类器**：见[神经网络基础第 4.1 节](/deep-learning/nn-basics/#41-logits-与-softmax)。
- **Wasserstein 距离**：把一个分布“搬”成另一个分布的最小代价，见 [GAN 篇第 5.2 节](/deep-learning/generative-models-2-gan/#52-wgan-和-wgan-gp)。
- **CLIP**：把图像和文本映射到同一个向量空间的双编码器，见 [ViT 与 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)。

## 1. 背景

### 1.1 为什么评测生成模型难

分类模型有标准答案：拿测试集算准确率就行。生成模型没有：“生成一张鞋子的图”有无数个正确答案，我们没法拿一张生成图去和某一张真实图逐像素比较。能比较的只有**两堆样本**：模型生成的一堆，和真实数据的一堆。好的生成模型要同时满足两点：

- **质量（保真度，fidelity）**：每一张生成图都像真的；
- **多样性（diversity）**：生成图合起来覆盖真实数据的各种变化，而不是只会生成几种。

还有一条路是算模型给测试集的似然（见[数学基础第 8 节](/deep-learning/math-foundation/#8-最大似然估计)），VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）的 ELBO 就是这样比较的。但 GAN 没有似然；扩散模型的似然可以算（见 [Score SDE 篇](/deep-learning/score-sde/)），但似然高不等于样本好看：似然主要由人眼不在乎的像素级细节决定。所以实际中都是直接比较样本。

<figure class="lm-fig">
<svg viewBox="0 0 780 235" xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="28" width="185" height="175" rx="8" fill="#fcfcfd" stroke="#d0d5dd"/>
  <text x="102" y="18" text-anchor="middle" font-weight="600">① 接近真实</text>
  <circle cx="87.5" cy="59.9" r="3.2" fill="#98a2b3"/>
  <circle cx="69.6" cy="81.8" r="3.2" fill="#98a2b3"/>
  <circle cx="60.0" cy="85.6" r="3.2" fill="#98a2b3"/>
  <circle cx="42.8" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="55.5" cy="124.6" r="3.2" fill="#98a2b3"/>
  <circle cx="67.5" cy="84.1" r="3.2" fill="#98a2b3"/>
  <circle cx="61.9" cy="80.7" r="3.2" fill="#98a2b3"/>
  <circle cx="53.4" cy="83.7" r="3.2" fill="#98a2b3"/>
  <circle cx="70.3" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="150.5" cy="80.8" r="3.2" fill="#98a2b3"/>
  <circle cx="140.3" cy="100.0" r="3.2" fill="#98a2b3"/>
  <circle cx="146.0" cy="77.4" r="3.2" fill="#98a2b3"/>
  <circle cx="138.0" cy="88.9" r="3.2" fill="#98a2b3"/>
  <circle cx="161.3" cy="80.0" r="3.2" fill="#98a2b3"/>
  <circle cx="137.3" cy="94.0" r="3.2" fill="#98a2b3"/>
  <circle cx="130.2" cy="79.8" r="3.2" fill="#98a2b3"/>
  <circle cx="149.7" cy="89.4" r="3.2" fill="#98a2b3"/>
  <circle cx="141.0" cy="90.4" r="3.2" fill="#98a2b3"/>
  <circle cx="73.9" cy="164.2" r="3.2" fill="#98a2b3"/>
  <circle cx="94.4" cy="134.6" r="3.2" fill="#98a2b3"/>
  <circle cx="108.0" cy="160.7" r="3.2" fill="#98a2b3"/>
  <circle cx="100.1" cy="141.2" r="3.2" fill="#98a2b3"/>
  <circle cx="105.3" cy="152.4" r="3.2" fill="#98a2b3"/>
  <circle cx="120.5" cy="161.2" r="3.2" fill="#98a2b3"/>
  <circle cx="107.1" cy="165.2" r="3.2" fill="#98a2b3"/>
  <circle cx="102.7" cy="142.8" r="3.2" fill="#98a2b3"/>
  <circle cx="111.4" cy="159.4" r="3.2" fill="#98a2b3"/>
  <circle cx="62.6" cy="79.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="67.5" cy="60.6" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="72.6" cy="93.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="47.0" cy="88.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="54.4" cy="96.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="42.6" cy="77.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="72.8" cy="100.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="41.3" cy="82.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="68.6" cy="81.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="157.5" cy="69.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="143.9" cy="71.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="155.5" cy="82.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="135.9" cy="64.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="158.5" cy="91.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="148.3" cy="95.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="143.8" cy="76.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="131.2" cy="74.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="155.1" cy="66.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="98.4" cy="149.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="107.5" cy="159.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="91.3" cy="134.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="105.0" cy="166.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="113.3" cy="155.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="101.5" cy="156.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="102.3" cy="162.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="96.3" cy="154.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="103.8" cy="159.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <text x="102" y="225" text-anchor="middle" class="sm">P 高，R 高</text>
  <rect x="203" y="28" width="185" height="175" rx="8" fill="#fcfcfd" stroke="#d0d5dd"/>
  <text x="296" y="18" text-anchor="middle" font-weight="600">② 质量差：偏离数据</text>
  <circle cx="280.5" cy="59.9" r="3.2" fill="#98a2b3"/>
  <circle cx="262.6" cy="81.8" r="3.2" fill="#98a2b3"/>
  <circle cx="253.0" cy="85.6" r="3.2" fill="#98a2b3"/>
  <circle cx="235.8" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="248.5" cy="124.6" r="3.2" fill="#98a2b3"/>
  <circle cx="260.5" cy="84.1" r="3.2" fill="#98a2b3"/>
  <circle cx="254.9" cy="80.7" r="3.2" fill="#98a2b3"/>
  <circle cx="246.4" cy="83.7" r="3.2" fill="#98a2b3"/>
  <circle cx="263.3" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="343.5" cy="80.8" r="3.2" fill="#98a2b3"/>
  <circle cx="333.3" cy="100.0" r="3.2" fill="#98a2b3"/>
  <circle cx="339.0" cy="77.4" r="3.2" fill="#98a2b3"/>
  <circle cx="331.0" cy="88.9" r="3.2" fill="#98a2b3"/>
  <circle cx="354.3" cy="80.0" r="3.2" fill="#98a2b3"/>
  <circle cx="330.3" cy="94.0" r="3.2" fill="#98a2b3"/>
  <circle cx="323.2" cy="79.8" r="3.2" fill="#98a2b3"/>
  <circle cx="342.7" cy="89.4" r="3.2" fill="#98a2b3"/>
  <circle cx="334.0" cy="90.4" r="3.2" fill="#98a2b3"/>
  <circle cx="266.9" cy="164.2" r="3.2" fill="#98a2b3"/>
  <circle cx="287.4" cy="134.6" r="3.2" fill="#98a2b3"/>
  <circle cx="301.0" cy="160.7" r="3.2" fill="#98a2b3"/>
  <circle cx="293.1" cy="141.2" r="3.2" fill="#98a2b3"/>
  <circle cx="298.3" cy="152.4" r="3.2" fill="#98a2b3"/>
  <circle cx="313.5" cy="161.2" r="3.2" fill="#98a2b3"/>
  <circle cx="300.1" cy="165.2" r="3.2" fill="#98a2b3"/>
  <circle cx="295.7" cy="142.8" r="3.2" fill="#98a2b3"/>
  <circle cx="304.4" cy="159.4" r="3.2" fill="#98a2b3"/>
  <circle cx="256.5" cy="137.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="291.2" cy="148.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="238.8" cy="97.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="254.7" cy="129.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="296.8" cy="77.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="289.1" cy="71.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="254.8" cy="115.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="266.2" cy="142.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="367.9" cy="141.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="351.7" cy="81.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="352.4" cy="90.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="315.6" cy="83.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="349.1" cy="132.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="312.4" cy="105.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="321.6" cy="50.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="304.3" cy="57.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="363.9" cy="107.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="296.2" cy="156.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="325.8" cy="165.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="312.4" cy="145.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="259.8" cy="174.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="253.9" cy="153.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="292.6" cy="183.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="287.6" cy="126.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="298.3" cy="134.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="302.7" cy="149.6" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <text x="296" y="225" text-anchor="middle" class="sm">P 低，R 也低</text>
  <rect x="396" y="28" width="185" height="175" rx="8" fill="#fcfcfd" stroke="#d0d5dd"/>
  <text x="488" y="18" text-anchor="middle" font-weight="600">③ 多样性差：挤在一起</text>
  <circle cx="473.5" cy="59.9" r="3.2" fill="#98a2b3"/>
  <circle cx="455.6" cy="81.8" r="3.2" fill="#98a2b3"/>
  <circle cx="446.0" cy="85.6" r="3.2" fill="#98a2b3"/>
  <circle cx="428.8" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="441.5" cy="124.6" r="3.2" fill="#98a2b3"/>
  <circle cx="453.5" cy="84.1" r="3.2" fill="#98a2b3"/>
  <circle cx="447.9" cy="80.7" r="3.2" fill="#98a2b3"/>
  <circle cx="439.4" cy="83.7" r="3.2" fill="#98a2b3"/>
  <circle cx="456.3" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="536.5" cy="80.8" r="3.2" fill="#98a2b3"/>
  <circle cx="526.3" cy="100.0" r="3.2" fill="#98a2b3"/>
  <circle cx="532.0" cy="77.4" r="3.2" fill="#98a2b3"/>
  <circle cx="524.0" cy="88.9" r="3.2" fill="#98a2b3"/>
  <circle cx="547.3" cy="80.0" r="3.2" fill="#98a2b3"/>
  <circle cx="523.3" cy="94.0" r="3.2" fill="#98a2b3"/>
  <circle cx="516.2" cy="79.8" r="3.2" fill="#98a2b3"/>
  <circle cx="535.7" cy="89.4" r="3.2" fill="#98a2b3"/>
  <circle cx="527.0" cy="90.4" r="3.2" fill="#98a2b3"/>
  <circle cx="459.9" cy="164.2" r="3.2" fill="#98a2b3"/>
  <circle cx="480.4" cy="134.6" r="3.2" fill="#98a2b3"/>
  <circle cx="494.0" cy="160.7" r="3.2" fill="#98a2b3"/>
  <circle cx="486.1" cy="141.2" r="3.2" fill="#98a2b3"/>
  <circle cx="491.3" cy="152.4" r="3.2" fill="#98a2b3"/>
  <circle cx="506.5" cy="161.2" r="3.2" fill="#98a2b3"/>
  <circle cx="493.1" cy="165.2" r="3.2" fill="#98a2b3"/>
  <circle cx="488.7" cy="142.8" r="3.2" fill="#98a2b3"/>
  <circle cx="497.4" cy="159.4" r="3.2" fill="#98a2b3"/>
  <circle cx="450.7" cy="87.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="448.9" cy="87.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="445.7" cy="87.6" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="448.0" cy="90.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="454.2" cy="83.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="451.4" cy="87.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="448.4" cy="89.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="449.8" cy="83.6" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="450.3" cy="87.6" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="526.3" cy="79.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="527.5" cy="84.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="523.1" cy="81.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="525.8" cy="81.6" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="530.4" cy="83.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="523.5" cy="81.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="525.9" cy="88.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="525.6" cy="83.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="527.3" cy="82.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="496.7" cy="151.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="492.9" cy="153.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="492.6" cy="150.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="495.4" cy="152.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="491.1" cy="150.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="489.2" cy="154.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="493.5" cy="154.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="494.0" cy="154.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="491.1" cy="155.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <text x="488" y="225" text-anchor="middle" class="sm">P 高，R 低</text>
  <rect x="589" y="28" width="185" height="175" rx="8" fill="#fcfcfd" stroke="#d0d5dd"/>
  <text x="682" y="18" text-anchor="middle" font-weight="600">④ 缺模式：少了一团</text>
  <circle cx="666.5" cy="59.9" r="3.2" fill="#98a2b3"/>
  <circle cx="648.6" cy="81.8" r="3.2" fill="#98a2b3"/>
  <circle cx="639.0" cy="85.6" r="3.2" fill="#98a2b3"/>
  <circle cx="621.8" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="634.5" cy="124.6" r="3.2" fill="#98a2b3"/>
  <circle cx="646.5" cy="84.1" r="3.2" fill="#98a2b3"/>
  <circle cx="640.9" cy="80.7" r="3.2" fill="#98a2b3"/>
  <circle cx="632.4" cy="83.7" r="3.2" fill="#98a2b3"/>
  <circle cx="649.3" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="729.5" cy="80.8" r="3.2" fill="#98a2b3"/>
  <circle cx="719.3" cy="100.0" r="3.2" fill="#98a2b3"/>
  <circle cx="725.0" cy="77.4" r="3.2" fill="#98a2b3"/>
  <circle cx="717.0" cy="88.9" r="3.2" fill="#98a2b3"/>
  <circle cx="740.3" cy="80.0" r="3.2" fill="#98a2b3"/>
  <circle cx="716.3" cy="94.0" r="3.2" fill="#98a2b3"/>
  <circle cx="709.2" cy="79.8" r="3.2" fill="#98a2b3"/>
  <circle cx="728.7" cy="89.4" r="3.2" fill="#98a2b3"/>
  <circle cx="720.0" cy="90.4" r="3.2" fill="#98a2b3"/>
  <circle cx="652.9" cy="164.2" r="3.2" fill="#98a2b3"/>
  <circle cx="673.4" cy="134.6" r="3.2" fill="#98a2b3"/>
  <circle cx="687.0" cy="160.7" r="3.2" fill="#98a2b3"/>
  <circle cx="679.1" cy="141.2" r="3.2" fill="#98a2b3"/>
  <circle cx="684.3" cy="152.4" r="3.2" fill="#98a2b3"/>
  <circle cx="699.5" cy="161.2" r="3.2" fill="#98a2b3"/>
  <circle cx="686.1" cy="165.2" r="3.2" fill="#98a2b3"/>
  <circle cx="681.7" cy="142.8" r="3.2" fill="#98a2b3"/>
  <circle cx="690.4" cy="159.4" r="3.2" fill="#98a2b3"/>
  <circle cx="650.5" cy="86.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="652.0" cy="102.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="646.6" cy="84.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="651.9" cy="108.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="641.7" cy="87.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="642.5" cy="101.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="623.8" cy="92.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="657.1" cy="79.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="660.4" cy="93.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="638.0" cy="90.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="627.1" cy="81.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="664.1" cy="78.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="664.3" cy="87.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="654.9" cy="88.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="694.3" cy="76.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="721.1" cy="70.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="704.2" cy="87.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="711.9" cy="64.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="711.5" cy="92.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="713.8" cy="93.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="735.8" cy="83.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="706.6" cy="68.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="718.7" cy="92.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="722.0" cy="89.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="714.1" cy="86.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="713.8" cy="79.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="704.8" cy="65.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="713.7" cy="70.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <text x="682" y="225" text-anchor="middle" class="sm">P 高，R 约 2/3</text>
</svg>
<figcaption>图 1：灰点是真实数据，橙圈是生成样本。② 每个样本都不像真的；③ 样本都像真的，但只集中在几处；④ 样本都像真的，但少了一类。一个数（如 FID）只能说“差了多少”，精确率 P 和召回率 R 能说出差在哪里。</figcaption>
</figure>

图 1 是三种典型的失败。第 7 节的精确率与召回率就是为了区分它们设计的：精确率低说明样本不像真的（②），召回率低说明多样性不够或缺了模式（③、④）。GAN 的模式坍缩（见 [GAN 篇第 3.8 节](/deep-learning/generative-models-2-gan/#38-训练中的难点)）就是 ③、④ 这一类。

### 1.2 读完这一章应该知道什么

读完这一章，应该知道：生成模型的评测只能比较“生成的一堆”和“真实的一堆”；好的生成模型要同时有质量和多样性，一个数（如 FID）说不出差在哪里，精确率和召回率可以。后面各章依次展开：[第 3 节](#3-在特征空间里比较)说明为什么在特征空间里比较，[第 4 节](#4-inception-score)到[第 6 节](#6-kid)讲 IS、FID、KID，[第 7 节](#7-精确率与召回率)讲精确率与召回率，[第 8 节](#8-条件生成clip-score)讲文生图的 CLIP score，[第 9 节](#9-实验fashionmnist)用 FashionMNIST 上的“假生成器”检验这些指标。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape（本文实验） |
|---|---|---|---|
| $$\phi(\cdot)$$ | 特征提取器（Inception-v3 的 pool3 层；本文实验里是一个小 CNN） | `net.features` | 图像 → $$d$$ 维 |
| $$d$$ | 特征维数 | `feats.shape[1]` | 2048（Inception），128（本文） |
| $$\{x_i\}_{i=1}^{N}$$ | 生成样本的特征 | `fake`、`feats_a` | `[N, d]` |
| $$\{y_j\}_{j=1}^{M}$$ | 真实样本的特征 | `real`、`feats_b` | `[M, d]` |
| $$p(y\mid x)$$ | 分类器对一张图的类别概率 | `probs` | `[N, C]` |
| $$\mu_g, \Sigma_g$$ / $$\mu_r, \Sigma_r$$ | 生成 / 真实特征的均值和协方差 | `mu1, s1` / `mu2, s2` | `[d]`、`[d, d]` |
| $$k(x, y)$$ | KID 的核函数 | `(x @ y.T / d + 1) ** 3` | |
| $$\text{NN}_k(x)$$ | 同一堆里离 $$x$$ 第 $$k$$ 近的点 | `_knn_radius` | |

## 3. 在特征空间里比较

直接在像素上比较两堆图像效果很差：图像平移一个像素，像素距离就变得很大，但人看起来没区别。所以这些指标都先把图像送进一个预训练的分类网络，取它的中间特征来比较。几乎所有论文用的都是 ImageNet 上训练的 **Inception-v3**：

- IS 用它最后的 softmax 输出 $$p(y\mid x)$$（1000 类）；
- FID、KID、精确率与召回率用它最后一个池化层（pool3）的 2048 维特征。

这些特征对语义（是什么物体、什么纹理）敏感，对像素级的小变化不敏感，比较接近人的感受。代价是：**指标的好坏完全取决于这个网络**。它没见过的东西（比如人脸的细节、医学图像）它分辨不出来；它在意的东西（ImageNet 的类别）会被过度看重 [[8]](#ref-8)。近年也有人改用自监督模型 DINOv2（见[Vecset 篇第 5.5 节](/deep-learning/3dgen-vecset/#55-图像条件dinov2-和-clip)） 的特征 [[11]](#ref-11)。

> **易错点**：不同实现里的 “Inception-v3” 权重不一样。原始 FID 用的是 TensorFlow 版的权重，PyTorch 的 `pytorch-fid` 移植了这套权重；直接用 torchvision 自带的 Inception-v3 算出的 FID 和论文里的数不能比。

本文的实验没法下载 Inception 权重，而且 FashionMNIST 是 28×28 的灰度图，不适合 ImageNet 网络。我们在 FashionMNIST 上训练一个小 CNN 分类器（两层卷积 + 128 维全连接，测试集准确率 88.9%），用它的 128 维特征代替 pool3，10 类 softmax 代替 IS 的 1000 类。公式和论文完全一样，只是数值不能和论文里的 FID 比。[Score SDE 篇](/deep-learning/score-sde/)和 [DiT 篇](/deep-learning/dit/)里的“特征 FD”用的也是这种做法，但特征来自另一个单独训练的小分类器（测试集准确率 89.3%），特征空间不同，那两篇的特征 FD 和本文的 FID 数值也不能互相比较。

## 4. Inception Score

### 4.1 定义

IS [[1]](#ref-1) 只看生成样本，不看真实数据。它的想法是：好的生成样本应该满足两点：

1. **每张图类别明确**：分类器对单张图的预测 $$p(y\mid x)$$ 很尖（熵低）；
2. **整体类别多样**：所有图的平均预测 $$p(y) = \mathbb{E}_x[p(y\mid x)]$$ 很平（熵高）。

两者的差距用 KL 散度（见[数学基础第 7.1–7.2 节](/deep-learning/math-foundation/#71-熵和交叉熵)）衡量，再取指数：

<span id="eq-1"></span>

$$
\text{IS} = \exp\Big(\mathbb{E}_x\, \mathrm{KL}\big(p(y\mid x)\,\Vert\, p(y)\big)\Big)
\tag{1}
$$

把指数里的期望按 KL 和熵的定义展开，正好等于类别边缘熵减去条件熵（即图像 $$x$$ 与类别 $$y$$ 之间的**互信息**）：

$$
\begin{aligned}
\mathbb{E}_x\big[\mathrm{KL}\big(p(y\mid x)\,\Vert\, p(y)\big)\big]
&= \mathbb{E}_x\left[\sum_y p(y\mid x)\log p(y\mid x) - \sum_y p(y\mid x)\log p(y)\right] \\
&= -\mathbb{E}_x\big[H(y\mid x)\big] - \sum_y \underbrace{\mathbb{E}_x[p(y\mid x)]}_{p(y)}\log p(y) \\
&= H(y) - \mathbb{E}_x\big[H(y\mid x)\big].
\end{aligned}
$$

所以 IS 在“$$p(y)$$ 均匀（$$H(y) = \log C$$）、每个 $$p(y\mid x)$$ 是 one-hot（$$H(y\mid x) = 0$$）”时取到最大值 $$e^{\log C} = C$$。[第 5.6 节](#56-一个可以运行的最小例子)的例子就是这三种情况。

### 4.2 实现

```python
def inception_score(probs, splits=10, eps=1e-12):
    """probs: (N, C) softmax outputs. Averaged over `splits` chunks, as in the paper."""
    scores = []
    for p in np.array_split(probs, splits):
        py = p.mean(0, keepdims=True)                           # 边缘分布 p(y)
        kl = (p * (np.log(p + eps) - np.log(py + eps))).sum(1)  # 每张图的 KL(p(y|x) || p(y))
        scores.append(np.exp(kl.mean()))
    return float(np.mean(scores)), float(np.std(scores))
```

原论文把 5 万张样本分成 10 份，各算一个 IS，报告均值和标准差。

### 4.3 局限

- **不看真实数据。** 生成一堆类别清晰但和训练集完全不像的图，IS 也可以很高。
- **看不到类内的多样性。** 只要每类数量差不多、每张图类别明确，每类只生成一张图（重复 5000 次）的 IS 也接近最大值。第 9 节的“50 张不同的图”就是这种情况。
- **只对有类别的数据有意义**，而且依赖分类器的类别定义：在人脸、卧室这类单一类别的数据上，IS 几乎没有信息。

所以 IS 现在主要作为 ImageNet 类别条件生成的附加指标，主指标是 FID。

## 5. FID

### 5.1 定义

FID [[2]](#ref-2) 比较生成样本和真实样本：把两堆特征各拟合一个高斯，$$\mathcal N(\mu_g, \Sigma_g)$$ 和 $$\mathcal N(\mu_r, \Sigma_r)$$，计算两个高斯之间的 Fréchet 距离的平方：

<span id="eq-2"></span>

$$
\text{FID} = \lVert \mu_g - \mu_r \rVert^2 + \operatorname{Tr}\Big(\Sigma_g + \Sigma_r - 2\,(\Sigma_g \Sigma_r)^{1/2}\Big)
\tag{2}
$$

两个高斯之间的 Fréchet 距离就是它们的 2-Wasserstein 距离，FID 是它的平方：把一个高斯“搬”成另一个的最小均方代价。第一项是均值之差（整体偏了多少），第二项比较协方差（变化的方向和幅度对不对），其中 $$(\Sigma_g\Sigma_r)^{1/2}$$ 是矩阵平方根（满足 $$M^2 = \Sigma_g\Sigma_r$$ 的矩阵；因为 $$\Sigma_g, \Sigma_r$$ 均半正定，$$\Sigma_g\Sigma_r$$ 与对称半正定矩阵 $$\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2}$$ 相似，其特征值全部是非负实数，因此理论上不存在虚部，代码里 `sqrtm` 后取 `.real` 只是滤掉极小的浮点虚部）。一维时第二项是 $$\sigma_g^2 + \sigma_r^2 - 2\sigma_g\sigma_r = (\sigma_g - \sigma_r)^2$$，就是[第 5.5 节](#55-手算一遍一维的-fid)里的公式。两个分布完全相同时 FID = 0。

FID 同时受质量和多样性影响：样本质量差，均值和协方差都会偏；多样性不够，$$\Sigma_g$$ 会变“小”。代价是它只给一个数，分不出是哪种问题。

### 5.2 实现

```python
from scipy import linalg

def gaussian_stats(feats):
    feats = np.asarray(feats, dtype=np.float64)
    return feats.mean(0), np.cov(feats, rowvar=False)

def frechet_distance(mu1, s1, mu2, s2):
    covmean = linalg.sqrtm(s1 @ s2)                     # 矩阵平方根 (Σ1 Σ2)^{1/2}
    if not np.isfinite(covmean).all():                  # 乘积接近奇异：对角线加一个小量再算
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
    covmean = covmean.real                              # 数值误差带来的很小的虚部
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))

def fid(feats_a, feats_b):
    return frechet_distance(*gaussian_stats(feats_a), *gaussian_stats(feats_b))
```

| [式 (2)](#eq-2) | 代码 |
|---|---|
| $$\mu, \Sigma$$ | `gaussian_stats`：`mean(0)`、`np.cov(..., rowvar=False)` |
| $$(\Sigma_g \Sigma_r)^{1/2}$$ | `linalg.sqrtm(s1 @ s2)` |
| $$\lVert \mu_g - \mu_r \rVert^2$$ | `diff @ diff` |
| $$\operatorname{Tr}(\cdot)$$ | `np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean)` |

> **易错点**：
> - $$\Sigma_g\Sigma_r$$ 一般不对称，`sqrtm` 的结果可能带很小的虚部，取 `.real` 即可；虚部很大说明协方差估计有问题（比如样本数少于特征维数，协方差矩阵奇异）。
> - 计算要用 float64。2048 维的协方差在 float32 下误差会明显影响结果。
> - 真实数据的 $$\mu_r, \Sigma_r$$ 只算一次，存下来反复用。

### 5.3 样本数带来的偏差

[式 (2)](#eq-2) 里的 $$\mu$$、$$\Sigma$$ 是用有限样本估计的。即使生成样本和真实样本来自同一个分布，样本数 $$N$$ 有限时 FID 也大于 0，而且 $$N$$ 越小越大 [[3]](#ref-3)：协方差的估计误差会让矩阵平方根那一项系统性地偏小。Chong 和 Forsyth [[6]](#ref-6) 发现 FID 大约是 $$1/N$$ 的线性函数：

$$
\text{FID}_N \approx \text{FID}_\infty + \frac{c}{N}
$$

其中 $$c$$ 和生成器有关。参考集的统计量也是用有限样本估计的，参考集大小 $$M$$ 固定时，它的估计误差给 FID 留下一个不随 $$N$$ 减小的下限（同样约按 $$1/M$$ 变化），这时 $$\text{FID}_\infty$$ 应理解为“$$N \to \infty$$、参考集不变时”的值。后果是：**不同 $$N$$ 下算出的 FID 不能比较**，甚至同一个 $$N$$ 下，$$c$$ 不同的两个模型的排序也可能随 $$N$$ 改变。所以论文都约定用 5 万张生成样本（写作 FID-50k），参考统计量用整个训练集。第 9.3 节的实验里，$$N = 250$$ 时“完美生成器”的 FID 比 $$N = 5000$$ 时“加了轻微噪声”的生成器还差。

### 5.4 其他易错点

- **预处理。** 图像缩放到 299×299 的方法（双线性、双三次、是否抗锯齿）、是否先存成 JPEG，都会让 FID 变化好几个点 [[7]](#ref-7)。生成图和真实图必须用完全相同的处理流程；clean-fid 库就是为了统一这一点。
- **参考集。** 用训练集还是测试集、用多少张，都要和比较的论文一致。不同数据集、不同分辨率的 FID 不能比。
- **只用到前两阶统计量。** 两个均值和协方差都相同、但形状完全不同的分布，FID 为 0。
- **可以被“刷”。** FID 对 Inception 的 ImageNet 类别特别敏感：让生成图的“ImageNet 类别分布”更接近真实数据，就能降低 FID，而图像本身不变好 [[8]](#ref-8)。用 FID 选超参数没问题，但不要直接对它优化。
- **发现不了记忆。** 直接输出训练集的图，FID 几乎是 0（第 9 节的第一行）。检查是否记忆训练集，要另外找每张生成图在训练集里的最近邻。

### 5.5 手算一遍：一维的 FID

FID 把两堆样本各看成一个高斯分布，再算两个高斯之间的距离。一维时公式很简单：真实数据 $$\mathcal N(\mu_1, \sigma_1^2)$$，生成数据 $$\mathcal N(\mu_2, \sigma_2^2)$$，

$$
\text{FID} = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2
$$

比如真实数据 $$\mathcal N(0, 1)$$，生成数据 $$\mathcal N(0.5, 0.8^2)$$：均值差贡献 $$0.5^2 = 0.25$$，标准差差贡献 $$(1 - 0.8)^2 = 0.04$$，FID = 0.29。均值差对应“生成的东西整体偏了”，标准差差对应“变化范围不对”（$$\sigma_2 < \sigma_1$$ 是多样性不够）。高维时均值变成向量，标准差变成协方差矩阵，见[第 5.1 节](#51-定义)。

### 5.6 一个可以运行的最小例子

下面用 NumPy 验证一维 FID，并在三个类别上算 IS（[第 4 节](#4-inception-score)）：

```python
import numpy as np

rng = np.random.default_rng(0)
real = rng.normal(0.0, 1.0, 100_000)
fake = rng.normal(0.5, 0.8, 100_000)
fid_1d = (real.mean() - fake.mean()) ** 2 + (real.std() - fake.std()) ** 2
print(round(fid_1d, 3))                                     # 0.291，理论值 0.29

def inception_score(p):  # p: (N, C)，分类器对每张图的 softmax 输出
    py = p.mean(0)       # 边缘分布 p(y)
    kl = (p * (np.log(p + 1e-12) - np.log(py + 1e-12))).sum(1)
    return np.exp(kl.mean())

eye = np.eye(3)
print(round(inception_score(eye[[0, 1, 2] * 100]), 3))      # 3.0：每张都很确定，三类一样多
print(round(inception_score(eye[[0] * 300]), 3))            # 1.0：每张都很确定，但全是同一类
print(round(inception_score(np.full((300, 3), 1 / 3)), 3))  # 1.0：每张都不确定
```

IS 的最大值是类别数（这里是 3），只有“每张图类别明确”和“各类一样多”同时满足时才能取到。

## 6. KID

KID [[3]](#ref-3) 不拟合高斯，而是用**最大均值差异（maximum mean discrepancy，MMD）**比较两堆特征。直觉上，先通过特征映射 $$\phi$$ 把样本投到高维空间，再比较两个分布均值嵌入的平方距离 $$\text{MMD}^2(P, Q) = \lVert \mathbb{E}_P[\phi(x)] - \mathbb{E}_Q[\phi(y)]\rVert^2$$；用核函数 $$k(x, y) = \langle \phi(x), \phi(y)\rangle$$ 展开平方，就能完全避开显式构造 $$\phi$$，直接写成三项独立样本之间的期望：

$$
\text{MMD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}\big[k(x, x')\big] + \mathbb{E}_{y, y' \sim Q}\big[k(y, y')\big] - 2\,\mathbb{E}_{x \sim P,\, y \sim Q}\big[k(x, y)\big].
$$

通俗地说，就是在比较“同一堆内部两点的平均相似度”和“两堆之间两点的平均相似度”。KID 选用三次多项式核（隐式同时比较均值、协方差与三阶矩/偏度，不再局限于高斯假设）：

$$
k(x, y) = \Big(\frac{x^\top y}{d} + 1\Big)^3
$$

因为上式前两项要求 $$x, x'$$ 是从同一分布抽出的两个**独立**样本，所以在有限样本（$$N$$ 个生成特征 $$x_i$$，$$M$$ 个真实特征 $$y_j$$）上必须去掉 $$i = i'$$ 与 $$j = j'$$ 的对角线项，才能得到 MMD² 的无偏估计：

<span id="eq-3"></span>

$$
\widehat{\text{MMD}}^2 = \frac{1}{N(N-1)}\sum_{i\ne i'} k(x_i, x_{i'}) + \frac{1}{M(M-1)}\sum_{j\ne j'} k(y_j, y_{j'}) - \frac{2}{NM}\sum_{i,j} k(x_i, y_j)
\tag{3}
$$

前两项去掉了 $$i = i'$$ 的对角线（一个点和自己的相似度），所以估计量的期望正好等于真实的 MMD²：**无偏**。两个分布相同时，它的期望是 0，单次估计可以是负数。

```python
def kid(feats_a, feats_b, subsets=50, subset_size=1000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(feats_a, np.float64), np.asarray(feats_b, np.float64)
    d = a.shape[1]
    m = min(subset_size, len(a), len(b))
    vals = []
    for _ in range(subsets):                                     # 多个随机子集上取平均
        x = a[rng.choice(len(a), m, replace=False)]
        y = b[rng.choice(len(b), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        mmd = ((kxx.sum() - np.trace(kxx)) / (m * (m - 1))      # 去掉对角线：无偏
               + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
               - 2 * kxy.mean())
        vals.append(mmd)
    return float(np.mean(vals)), float(np.std(vals))
```

和 FID 比，KID 的好处是无偏，样本少时（比如只有几千张图的小数据集）也能比较；缺点是方差较大，所以要在多个子集上平均，并报告标准差。KID 的数值通常很小，论文里常乘以 $$10^3$$ 报告；本文第 9 节的表格给的是没有乘 $$10^3$$ 的原始值。

## 7. 精确率与召回率

### 7.1 定义

FID 把质量和多样性混在一个数里。精确率与召回率 [[4]](#ref-4)[[5]](#ref-5) 借用分类里的说法，把它们拆开：

- **精确率（precision）**：生成样本中，落在“真实数据流形”上的比例。量的是质量：生成的东西像不像真的。
- **召回率（recall）**：真实样本中，落在“生成数据流形”上的比例。量的是多样性：真实数据被覆盖了多少。

关键是怎样估计一堆样本的“流形”。改进版 [[5]](#ref-5) 用 k 近邻：以每个样本为球心、以它到同一堆里第 $$k$$ 近邻的距离为半径画一个球，所有球的并集就是这堆样本占据的区域（$$k = 3$$）：

<span id="eq-4"></span>

$$
\text{precision} = \frac{1}{N}\sum_{i} \mathbb 1\Big[\exists\, j:\ \lVert x_i - y_j\rVert \le \lVert y_j - \text{NN}_k(y_j)\rVert\Big]
\tag{4}
$$

召回率把两堆的角色交换。

<figure class="lm-fig">
<svg viewBox="0 0 780 250" xmlns="http://www.w3.org/2000/svg">
  <rect x="15" y="30" width="360" height="185" rx="8" fill="#fcfcfd" stroke="#d0d5dd"/>
  <text x="195" y="20" text-anchor="middle" font-weight="600">精确率：生成样本落在真实样本的球里吗？</text>
  <clipPath id="cp0"><rect x="15" y="30" width="360" height="185" rx="8"/></clipPath>
  <g clip-path="url(#cp0)">
  <circle cx="105.0" cy="115.0" r="30.4" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="135.0" cy="110.0" r="30.4" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="120.0" cy="145.0" r="20.6" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="150.0" cy="140.0" r="30.4" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="100.0" cy="150.0" r="35.4" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="130.0" cy="128.0" r="19.7" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="240.0" cy="115.0" r="26.2" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="270.0" cy="120.0" r="26.9" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="250.0" cy="150.0" r="20.6" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="280.0" cy="145.0" r="26.9" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="260.0" cy="132.0" r="20.6" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="235.0" cy="140.0" r="25.5" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  </g>
  <circle cx="105.0" cy="115.0" r="3" fill="#98a2b3"/>
  <circle cx="135.0" cy="110.0" r="3" fill="#98a2b3"/>
  <circle cx="120.0" cy="145.0" r="3" fill="#98a2b3"/>
  <circle cx="150.0" cy="140.0" r="3" fill="#98a2b3"/>
  <circle cx="100.0" cy="150.0" r="3" fill="#98a2b3"/>
  <circle cx="130.0" cy="128.0" r="3" fill="#98a2b3"/>
  <circle cx="240.0" cy="115.0" r="3" fill="#98a2b3"/>
  <circle cx="270.0" cy="120.0" r="3" fill="#98a2b3"/>
  <circle cx="250.0" cy="150.0" r="3" fill="#98a2b3"/>
  <circle cx="280.0" cy="145.0" r="3" fill="#98a2b3"/>
  <circle cx="260.0" cy="132.0" r="3" fill="#98a2b3"/>
  <circle cx="235.0" cy="140.0" r="3" fill="#98a2b3"/>
  <rect x="111.5" y="119.5" width="7" height="7" fill="#b5651d" stroke="#b5651d" stroke-width="1.5"/>
  <rect x="138.5" y="116.5" width="7" height="7" fill="#b5651d" stroke="#b5651d" stroke-width="1.5"/>
  <rect x="121.5" y="136.5" width="7" height="7" fill="#b5651d" stroke="#b5651d" stroke-width="1.5"/>
  <rect x="143.5" y="148.5" width="7" height="7" fill="#b5651d" stroke="#b5651d" stroke-width="1.5"/>
  <rect x="106.5" y="131.5" width="7" height="7" fill="#b5651d" stroke="#b5651d" stroke-width="1.5"/>
  <rect x="129.5" y="98.5" width="7" height="7" fill="#b5651d" stroke="#b5651d" stroke-width="1.5"/>
  <rect x="183.5" y="78.5" width="7" height="7" fill="white" stroke="#b5651d" stroke-width="1.5"/>
  <text x="195" y="236" text-anchor="middle" class="sm">实心方块 = 落在某个球里：6 / 7</text>
  <rect x="405" y="30" width="360" height="185" rx="8" fill="#fcfcfd" stroke="#d0d5dd"/>
  <text x="585" y="20" text-anchor="middle" font-weight="600">召回率：真实样本落在生成样本的球里吗？</text>
  <clipPath id="cp1"><rect x="405" y="30" width="360" height="185" rx="8"/></clipPath>
  <g clip-path="url(#cp1)">
  <circle cx="505.0" cy="123.0" r="19.7" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  <circle cx="532.0" cy="120.0" r="26.2" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  <circle cx="515.0" cy="140.0" r="19.7" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  <circle cx="537.0" cy="152.0" r="32.4" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  <circle cx="500.0" cy="135.0" r="15.8" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  <circle cx="523.0" cy="102.0" r="27.7" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  <circle cx="577.0" cy="82.0" r="58.9" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  </g>
  <circle cx="505.0" cy="123.0" r="3" fill="#b5651d"/>
  <circle cx="532.0" cy="120.0" r="3" fill="#b5651d"/>
  <circle cx="515.0" cy="140.0" r="3" fill="#b5651d"/>
  <circle cx="537.0" cy="152.0" r="3" fill="#b5651d"/>
  <circle cx="500.0" cy="135.0" r="3" fill="#b5651d"/>
  <circle cx="523.0" cy="102.0" r="3" fill="#b5651d"/>
  <circle cx="577.0" cy="82.0" r="3" fill="#b5651d"/>
  <rect x="491.5" y="111.5" width="7" height="7" fill="#98a2b3" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="521.5" y="106.5" width="7" height="7" fill="#98a2b3" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="506.5" y="141.5" width="7" height="7" fill="#98a2b3" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="536.5" y="136.5" width="7" height="7" fill="#98a2b3" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="486.5" y="146.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="516.5" y="124.5" width="7" height="7" fill="#98a2b3" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="626.5" y="111.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="656.5" y="116.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="636.5" y="146.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="666.5" y="141.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="646.5" y="128.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="621.5" y="136.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <text x="585" y="236" text-anchor="middle" class="sm">实心方块 = 落在某个球里：5 / 12</text>
</svg>
<figcaption>图 2：k = 2 时的两个方向。左：以真实样本（灰）为球心画球，7 个生成样本（方块）里 6 个落在球里，精确率 6/7。右：以生成样本（橙）为球心画球，12 个真实样本里 5 个落在球里，召回率 5/12：右边那团真实数据没被覆盖。右图上方那个离群的生成样本，球很大，这是 k 近邻估计的弱点。</figcaption>
</figure>

### 7.2 实现

```python
def _knn_radius(x, k):
    d = torch.cdist(x, x)                             # 同一堆内两两距离
    return d.kthvalue(k + 1, dim=1).values            # k + 1：最小的那个是到自己的距离 0

def precision_recall(real, fake, k=3):
    real = torch.as_tensor(np.asarray(real), dtype=torch.float32)
    fake = torch.as_tensor(np.asarray(fake), dtype=torch.float32)
    r_real, r_fake = _knn_radius(real, k), _knn_radius(fake, k)
    d = torch.cdist(fake, real)                                    # (N_fake, N_real)
    precision = (d <= r_real.unsqueeze(0)).any(1).float().mean().item()
    recall = (d.T <= r_fake.unsqueeze(0)).any(1).float().mean().item()
    return precision, recall
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 1–3 行（`_knn_radius`）**：计算同一堆样本内部的两两欧氏距离矩阵，取第 `k + 1` 小的值作为每个点的 $$k$$ 近邻半径（第 1 小的一定是点到自身的距离 0）。
- **第 9–11 行**：`d` 形状为 `(N_fake, N_real)`；`d <= r_real.unsqueeze(0)` 广播判断每个生成样本是否落在各个真实样本的球内，`.any(1)` 表示只要落进**任意一个**真实球就算命中，对所有生成样本取平均即精确率；转置 `d.T` 对称地算召回率。

</details>

`torch.cdist` 要存一个 $$N\times M$$ 的距离矩阵，5 万对 5 万时要分块算。原论文用 VGG-16 的特征，各用 5 万张样本。

> **易错点**：k 近邻的球对离群点很敏感。一个离群的真实样本附近点少，球很大，很多不好的生成样本会落进去，精确率偏高；生成样本里的离群点同样会让召回率偏高（图 2 右）。density 和 coverage [[10]](#ref-10) 就是针对这一点的修正。

### 7.3 质量和多样性的权衡

很多生成模型有一个旋钮，可以用多样性换质量：GAN 的截断技巧（只从 latent 分布的中心附近采样，见 [GAN 篇第 5.5 节](/deep-learning/generative-models-2-gan/#55-stylegan)），扩散模型的 CFG（见 [DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）的引导强度，语言模型的采样温度（见[LLM 基础第 6.3 节](/deep-learning/llm-basics/#63-温度)）。往一个方向拧，精确率上升、召回率下降。FID 在中间某处最低，单看 FID 只能找到这一点；画出精确率-召回率曲线，才能看到整个权衡。

## 8. 条件生成：CLIP score

文生图模型除了要生成好看的图，还要生成**符合 prompt** 的图。FID 只看图像分布，量不到这一点。常用的指标是 CLIP score [[9]](#ref-9)：把生成图和 prompt 分别送进 CLIP 的图像编码器和文本编码器，取两个向量的余弦相似度：

$$
\text{CLIP score}(I, T) = w \cdot \max\big(\cos(E_I(I), E_T(T)),\ 0\big)
$$

CLIPScore 原文取 $$w = 2.5$$；文生图论文里更常见的是 $$w = 100$$，对一批图取平均。它不需要参考图像。

```python
from torchmetrics.multimodal.clip_score import CLIPScore   # 需要下载 CLIP 权重，本文没有运行

metric = CLIPScore(model_name_or_path="openai/clip-vit-base-patch16")
# images: (B, 3, H, W) uint8；prompts: B 个字符串
score = metric(images, prompts)        # 返回 100 * cos 的平均
```

文生图论文常画 “FID 对 CLIP score” 的曲线：CFG 引导越强，图文越一致（CLIP score 上升），但多样性下降、FID 先降后升，和 7.3 节是同一个权衡。CLIP score 的局限：CLIP 本身数不清物体个数、分不清空间关系（“左边的猫，右边的狗”），这些错误它看不出来。

## 9. 实验：FashionMNIST

### 9.1 设置

- **特征提取器**：在 FashionMNIST 训练集上训练 2 轮的小 CNN（测试准确率 88.9%），用 128 维特征和 10 类 softmax（第 3 节）。
- **参考集**：1 万张测试图像。精确率与召回率只用其中 5000 张（和生成集一样多）。
- **“生成器”**：从训练集随机取 5000 张图，再按下表退化。每一种的缺陷事先知道。

| 名称 | 怎么造 | 缺陷 |
|---|---|---|
| real (train images) | 5000 张训练图，不做处理 | 无（但完全是训练集的复制） |
| noise σ | 加高斯噪声，σ = 0.05、0.1、0.2、0.4（像素范围 0–1） | 质量 |
| blur σ | 高斯模糊，σ = 0.5、1.0、1.5、2.0 像素 | 质量 |
| 5 of 10 classes | 只从前 5 个类别（T 恤、裤子、套头衫、连衣裙、外套）取 5000 张 | 缺模式 |
| 50 distinct images | 50 张训练图各重复 100 次，加 0.01 的噪声 | 多样性（模式坍缩） |

<figure><img src="/deep-learning/assets/metrics/sets.png" alt="每种生成集的示例图像" style="max-width:640px;width:100%"><figcaption>每种“假生成器”的示例图像，每行一种，名称见左侧。</figcaption></figure>

### 9.2 结果

| 生成集 | FID ↓ | KID ↓（原始值，未乘 $$10^3$$） | IS ↑ | 精确率 ↑ | 召回率 ↑ |
|---|---|---|---|---|---|
| real (train images) | **0.28** | −0.07 | 7.23 | 0.879 | 0.879 |
| noise 0.05 | 3.84 | 2.61 | 6.93 | 0.870 | 0.779 |
| noise 0.1 | 17.9 | 9.54 | 6.39 | 0.704 | 0.408 |
| noise 0.2 | 78.4 | 37.9 | 4.70 | 0.558 | 0.036 |
| noise 0.4 | 250 | 209 | 2.40 | 0.586 | 0.000 |
| blur 0.5 | 21.1 | 21.1 | 6.60 | 0.899 | 0.518 |
| blur 1.0 | 148 | 93.3 | 4.59 | 0.607 | 0.014 |
| blur 1.5 | 260 | 128 | 3.11 | 0.200 | 0.000 |
| blur 2.0 | 339 | 145 | 2.39 | 0.090 | 0.000 |
| 5 of 10 classes | 261 | 81.3 | 3.92 | 0.889 | 0.555 |
| 50 distinct images | 22.1 | 6.25 | **7.12** | 0.897 | **0.000** |

测试集本身的 IS 是 7.17（10 类的上限是 10）。KID 的数值比论文里大得多，是因为这里的特征没有像 Inception 特征那样的尺度，只看相对大小。

<figure><img src="/deep-learning/assets/metrics/precision_recall.png" alt="各生成集的精确率和召回率" style="max-width:600px;width:100%"><figcaption>各生成集的召回率（横轴）和精确率（纵轴），数值同上表。</figcaption></figure>

几点观察：

1. **“完美生成器”的精确率和召回率也不是 1**，而是 0.88。训练图和测试图是不同的样本，有些落在 k 近邻球之外，这是估计方法本身的误差。比较时应该看相对值。
2. **噪声和模糊：所有指标都在变差，单调性大致一致。** FID 对很小的退化也敏感：σ = 0.05 的噪声人眼几乎看不出，FID 已经从 0.28 升到 3.84。召回率比精确率掉得快：退化后的图整体移到真实数据流形的边上，有一部分还在真实球里（精确率尚可），但它们自己的球覆盖不到真实数据的大部分。精确率不是严格单调的（noise 0.4 的 0.586 略高于 noise 0.2 的 0.558），这是 k 近邻球的离群点问题（7.2 节）。
3. **5 of 10 classes：FID 很差（261，和 blur 1.5 差不多），但精确率很高（0.889），召回率约一半（0.555）。** 只看 FID，会以为图像质量很差；精确率和召回率说明图像本身没问题，问题是缺了一半类别。IS 也下降到 3.92（上限变成 5）。
4. **50 distinct images：IS 几乎和真实数据一样（7.12），FID 只是中等（22.1），召回率是 0。** 每类都有、每张都清楚，所以 IS 看不出问题；FID 和 blur 0.5 差不多，同样分不出是哪种问题；召回率直接指出：多样性没了。
5. **没有一个指标能发现“复制训练集”。** 第一行就是直接输出训练图：FID、KID、IS 和召回率都是表中最好的，精确率（0.879）也只比最高的 0.899 低一点。

### 9.3 样本数的影响

用同一个“完美生成器”（训练集图像），改变样本数 $$N$$：

<figure><img src="/deep-learning/assets/metrics/sample_size.png" alt="FID 和 KID 随样本数的变化" style="max-width:760px;width:100%"><figcaption>同一个“完美生成器”（训练集图像）在不同样本数 N 下的 FID（左）和 KID（右，误差棒是 20 个子集的标准差）。横轴是对数坐标。</figcaption></figure>

| $$N$$ | 250 | 500 | 1000 | 2000 | 5000 | 10000 | 20000 |
|---|---|---|---|---|---|---|---|
| FID | 7.01 | 2.68 | 1.22 | 0.84 | 0.38 | 0.18 | 0.14 |
| KID（原始值） | −0.43 | −0.64 | −0.31 | −0.02 | −0.05 | −0.05 | −0.08 |

- FID 随 $$N$$ 大约按 $$1/N$$ 下降，和 5.3 节一致：$$N \le 10000$$ 时 $$N \cdot \text{FID}$$ 大致在 1200–1900 之间。$$N = 20000$$ 时 $$N \cdot \text{FID}$$ 升到 2800，FID 只从 0.18 降到 0.14：参考集固定为 1 万张测试图，它自己的估计误差给 FID 留了一个不随 $$N$$ 下降的下限，$$N$$ 大到和参考集相当之后，这个下限开始占主导。$$N = 250$$ 时完美生成器的 FID（7.01）比 $$N = 5000$$ 时 noise 0.05 的 FID（3.84）还高：样本数不同时，FID 不能比较。
- KID 在所有 $$N$$ 下都在 0 附近，误差棒（20 个子集的标准差，$$N \ge 500$$ 时约 0.5，$$N = 250$$ 时约 1.4）都包含 0。$$N \ge 1000$$ 时子集大小固定为 1000，所以误差棒不再缩小。这里的特征维数只有 128；Inception 的 2048 维特征需要更多样本才能估准协方差，这也是 FID-50k 的由来。

## 10. 实际报告指标时

- **固定 $$N$$。** FID 用 5 万张生成样本，参考统计量用整个训练集（或论文约定的集合），写清楚是哪个。
- **固定预处理和权重。** 用和比较对象相同的库（`pytorch-fid`、`torch-fidelity`、clean-fid），不要自己用 torchvision 的 Inception。
- **多跑几个随机种子**，报告均值和波动；FID 相差不到 1 时往往不显著。
- **FID 之外至少再给一个能区分质量和多样性的指标**（精确率与召回率），条件生成再加 CLIP score 之类的一致性指标。
- **看样本。** 指标是辅助；最终还是要看图，必要时做人工评测。检查最近邻，排除复制训练集。

其他常见指标：

| 指标 | 用在哪里 | 做法 |
|---|---|---|
| FVD | 视频生成 | 和 FID 相同的公式，特征换成 I3D 视频分类网络的特征 |
| LPIPS | 重建、编辑、多样性 | 两张图在 VGG/AlexNet 特征上的距离，接近人的感知相似度 |
| FD-DINOv2 | 图像生成 | 和 FID 相同的公式，特征换成 DINOv2 [[11]](#ref-11) |
| 人工评测 / 竞技场 | 文生图、文生视频 | 让人两两比较，用 Elo 等方法排名 |

## 11. 总结

| 指标 | 量什么 | 优点 | 主要问题 |
|---|---|---|---|
| IS | 单张图类别明确 + 整体类别均匀 | 不需要真实数据 | 不看真实数据；看不到类内多样性；只适合有类别的数据 |
| FID | 两个高斯的 2-Wasserstein 距离的平方 | 同时反映质量和多样性；最通用 | 有偏，随 $$N$$ 变；对预处理敏感；一个数分不出问题在哪 |
| KID | 多项式核上的 MMD²（无偏） | 样本少时也能比 | 方差大，要多子集平均 |
| 精确率 / 召回率 | 生成落在真实流形 / 真实落在生成流形的比例 | 把质量和多样性分开 | k 近邻对离群点敏感；要存距离矩阵 |
| CLIP score | 图和 prompt 的 CLIP 余弦相似度 | 衡量条件是否被遵守 | 受 CLIP 本身能力限制（计数、空间关系） |

所有这些指标都在一个预训练网络的特征空间里比较两堆样本：网络看不出的差别，指标也看不出；没有一个指标能发现生成器在复制训练集。

## 12. 自检

1. 为什么不在像素空间里直接比较生成图和真实图的分布？
2. IS 的最大值是多少？在什么条件下取到？
3. 一个生成器对每个类别只会生成一张图（每类重复很多次），它的 IS、FID、召回率分别会怎样？
4. 写出一维高斯 $$\mathcal N(\mu_1,\sigma_1^2)$$ 和 $$\mathcal N(\mu_2,\sigma_2^2)$$ 的 FID。$$\sigma_2 \to 0$$ 时对应什么样的生成器？
5. 为什么样本数有限时 FID 偏大？两篇论文分别用 1 万张和 5 万张样本报告 FID，能直接比吗？
6. KID 的估计量为什么是无偏的？它为什么可能是负数？
7. 精确率和召回率分别对应图 1 里的哪几种失败？
8. 为什么 k 近邻版本的精确率和召回率对离群点敏感？
9. 把 CFG 的引导强度从 1 调大到 10，FID、精确率、召回率、CLIP score 大致会怎样变化？
10. 实验里 “5 of 10 classes” 的 FID 和 blur 1.5 差不多，两者的问题有什么不同？是哪个指标告诉我们的？
11. 为什么第 9 节里没有一个指标能发现“复制训练集”？应该怎么检查？
12. 如果你在一个新领域（比如医学图像）用 Inception 特征算 FID，可能有什么问题？

<details markdown="1">
<summary>参考答案</summary>

1. 像素距离对平移、轻微形变这类人眼不在乎的变化非常敏感，对语义变化反而不敏感；高维像素空间里样本也太稀疏，统计量估不准。预训练网络的特征更接近语义，维数也低。
2. 最大值是类别数 $$C$$。要同时满足：每张图的 $$p(y\mid x)$$ 是 one-hot（条件熵为 0），所有图的平均 $$p(y)$$ 是均匀分布（熵为 $$\log C$$）。
3. IS 接近最大值：每张图类别明确，各类数量相同。FID 会变差（协方差太小），但只是中等程度，和轻微模糊差不多（第 9 节的 50 张图：22.1）。召回率接近 0：生成样本的球几乎为零（重复的点之间距离为 0），覆盖不到真实数据。
4. $$(\mu_1-\mu_2)^2 + (\sigma_1-\sigma_2)^2$$。$$\sigma_2 \to 0$$ 是只会生成同一个值的生成器（完全的模式坍缩），FID 趋于 $$(\mu_1-\mu_2)^2 + \sigma_1^2$$。
5. 用 $$N$$ 个样本估计的协方差有随机误差，误差让 $$\operatorname{Tr}(\Sigma_g\Sigma_r)^{1/2}$$ 这一项系统性偏小，FID 系统性偏大，偏差大约正比于 $$1/N$$。1 万张和 5 万张的 FID 不能直接比，偏差项不同。
6. 估计量的每一项都是对应期望的无偏估计：同一堆内的项去掉了 $$i = i'$$ 的对角线，只用不同样本对。两个分布相同时期望为 0，有限样本下的估计围绕 0 波动，所以可以是负数。
7. 精确率低对应 ②（样本不像真的）。召回率低对应 ③（多样性不够）和 ④（缺了模式）。
8. 离群点附近同一堆的点很少，到第 $$k$$ 近邻的距离很大，它的球很大，会“吞下”很多本不该算作覆盖的点。真实数据里的离群点让精确率偏高，生成数据里的离群点让召回率偏高。
9. 精确率上升，召回率下降；CLIP score 上升（图文更一致）；FID 一般先下降再上升，最低点在中等引导强度。
10. “5 of 10 classes” 的每张图都是真实图像，问题是缺了一半的类别：精确率 0.889 很高，召回率 0.555 约一半。blur 1.5 是每张图都糊了：精确率 0.200、召回率 0。FID 分不出这两种情况，精确率与召回率能。
11. 这些指标都只比较“生成分布和真实分布像不像”，而训练集就是真实分布的样本，复制它当然最像。应该对每张生成图在训练集里找最近邻（在特征空间或像素空间），看是否几乎相同。
12. Inception 是在 ImageNet 自然图像上训练的，医学图像里重要的细节（病灶的形状、纹理）它可能不敏感，而它在意的 ImageNet 类别特征在这里没有意义。FID 可能和人的判断不一致。可以换成在该领域训练的特征提取器（本文的做法），或自监督的通用特征。

</details>

## 13. 要点回顾

- 生成模型没有标准答案，只能比较两堆样本；质量和多样性是两个不同的维度。
- 所有常用指标都在预训练网络（通常是 Inception-v3）的特征空间里比较，指标的能力受这个网络限制。
- IS 只看生成样本：每张图类别明确、整体类别均匀；看不到类内多样性，也不看真实数据。
- FID 把两堆特征各看成高斯，算 2-Wasserstein 距离的平方；它是有偏的，随样本数约按 $$1/N$$ 变化，必须固定 $$N$$（通常 5 万）、预处理和权重才能比较。
- KID 用多项式核上的 MMD²，无偏，适合样本少的情况。
- 精确率与召回率用 k 近邻球把质量和多样性分开；它们能区分 FID 分不出的问题（缺模式、模式坍缩、质量差）。
- 文生图再加 CLIP score 衡量图文一致性；引导强度、截断、温度都在质量和多样性之间权衡。
- 没有指标能发现复制训练集；最终还是要看样本、查最近邻。
