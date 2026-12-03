---
date: 2026-12-03 12:40:00 -0800
tags: [Diffusion, Flow Matching, DiT, "Paper Radar"]
keywords: >-
  RAD, Representation-Augmented Diffusions, representation alignment, REPA, SiT, DiT, DINOv2, variational lower bound, stochastic policy, flow matching, few-step sampling, latent interpolation.
summary: >-
  [前沿快读 · 未评审] 梳理 UC Irvine 的 Representation-Augmented Diffusions（RAD，arXiv:2611.38485）：把表示对齐（REPA）的语义潜变量 u_t 真正“喂回”去噪器，在变分下界中统一去噪与表示对齐，并借助随机策略与推理温度 β_inf 在不增加额外 NFE 的前提下大幅加速训练收敛与少步采样。
layout: note
title: "[前沿快读] RAD：把对齐表示喂回去噪器的表示增强扩散"
description: "Paper radar note on Representation-Augmented Diffusions (RAD, arXiv:2611.38485): augmenting each denoising step with a stochastic semantic representation u_t fed back into the denoiser."
---

<style>
.rad-fig{margin:1.5em 0}
.rad-fig svg{width:100%;height:auto;display:block}
.rad-fig figcaption{color:#667085;font-size:.9em;margin-top:.5em;line-height:1.6}
.rad-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;fill:#202124;stroke:none}
.rad-fig svg .lbl{font-size:13px;font-weight:700}
.rad-fig svg .sm{font-size:11.5px;fill:#52606d}
.rad-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#334155}
.rad-fig svg .blue{fill:#e6eef6;stroke:#2f5d8a;stroke-width:1.5}
.rad-fig svg .warm{fill:#f8ece0;stroke:#b5651d;stroke-width:1.5}
.rad-fig svg .green{fill:#e5f1e7;stroke:#3f7a4f;stroke-width:1.5}
.rad-fig svg .violet{fill:#efe8f6;stroke:#6a4c93;stroke-width:1.5}
.rad-fig svg .arrow{fill:none;stroke:#202124;stroke-width:1.5}
.rad-fig svg .dash{fill:none;stroke:#667085;stroke-width:1.4;stroke-dasharray:5 4}
</style>

# [前沿快读] RAD：把对齐表示喂回去噪器的表示增强扩散

> **论文雷达说明**：本文收录于本地私密论文雷达（`radar/`），暂不发布到公开站点（无论论文是否已正式发表，均先在此留档，不附自写代码）。待后续确认复现情况或研究节奏合适时，再决定是否转正或并入 [DiT 篇](/deep-learning/dit/) / [Flow Matching 篇](/deep-learning/flow-matching/)。

## 论文元信息

- **标题**：*Representation-Augmented Diffusions (RAD)*
- **作者与机构**：Farrin Marouf Sofian\*, Kushagra Pandey\*, Stephan Mandt（University of California, Irvine）
- **提交时间与状态**：2026-11-28 · arXiv 预印本（未同行评审；截至记录日项目页标注 Paper soon / Code soon）
- **链接**：[项目页](https://www.farrinsofian.com/rad) · [arXiv:2611.38485](https://arxiv.org/abs/2611.38485)
- **定位**：属于扩散/流匹配主干（DiT / SiT）上的**表示对齐与收敛加速**路线（REPA 系的直接演进）。

---

## 1. 要解决什么问题？

标准扩散模型与 [Flow Matching](/deep-learning/flow-matching/)（如 DiT、SiT）虽然生成画质极高，但**模型本身没有显式学习高层语义表示的机制**，训练需要极长的迭代步数（例如 SiT-XL/2 往往要训数百万步）才能收敛出好 FID。

此前最主流的加速方案是 **REPA（Representation Alignment）** 一类方法：在去噪网络中间层挂一个投影头，让中间特征去对齐一个冻结的视觉编码器（如 DINOv2）。但 REPA 有一个被长期忽略的结构缺口：

> **REPA 只在训练时预测对齐特征来提供辅助梯度，从未把预测出来的语义表示喂回 denoiser 去指导去噪；到了推理阶段，表示头直接被丢弃。**

RAD 要回答的核心问题是：**如果把语义表示做成每一步去噪的显式潜变量，并且真的喂回 denoiser，会发生什么？**

---

## 2. 核心 Idea（一句话）

在每一步去噪 $$t$$ 中引入一个紧凑的语义潜变量 $$u_t$$：先由去噪器浅层（例如 SiT 第 2 个 block）上的一个**随机策略（representation policy）** $$p_\phi(u_t \mid x_t)$$ 预测并采样出 $$u_t$$，再把它压缩成一个 token 并通过 AdaLN 风格调制**喂回同一个 block 之后的去噪层**，让后续层在 $$u_t$$ 条件下预测速度场 $$v_\theta(x_t, u_t, t)$$。

<figure class="rad-fig">
<svg viewBox="0 0 920 270" role="img" aria-label="RAD 每步预测并回喂语义表示 u_t 的方法流程图">
  <defs>
    <marker id="rad-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#202124"/></marker>
    <marker id="rad-ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#667085"/></marker>
  </defs>

  <!-- Main backbone flow -->
  <rect x="20" y="96" width="110" height="64" rx="8" class="blue"/>
  <text x="75" y="123" class="lbl" text-anchor="middle">噪声状态 x_t</text>
  <text x="75" y="143" class="sm" text-anchor="middle">noisy tokens</text>

  <rect x="165" y="96" width="145" height="64" rx="8" class="blue"/>
  <text x="237" y="123" class="lbl" text-anchor="middle">SiT Blocks 1…ℓ</text>
  <text x="237" y="143" class="sm" text-anchor="middle">浅层特征 h_t^ℓ（如 ℓ=2）</text>

  <!-- Step 1: Predict -->
  <rect x="355" y="24" width="195" height="64" rx="8" class="warm"/>
  <text x="452" y="50" class="lbl" text-anchor="middle">1. 预测与采样策略 p_φ</text>
  <text x="452" y="70" class="mono" text-anchor="middle">u_t ~ p_φ(u_t | h_t^ℓ)</text>

  <!-- Teacher alignment branch (training only) -->
  <rect x="355" y="186" width="195" height="64" rx="8" class="violet"/>
  <text x="452" y="212" class="lbl" text-anchor="middle">训练教师：冻结 DINOv2</text>
  <text x="452" y="232" class="mono" text-anchor="middle">q(u_t | f_pre(x_0)) · L_align</text>

  <!-- Step 2: Feed back / Inject -->
  <rect x="590" y="96" width="145" height="64" rx="8" class="green"/>
  <text x="662" y="120" class="lbl" text-anchor="middle">2. 归一化并回喂</text>
  <text x="662" y="139" class="sm" text-anchor="middle">压缩为 1 token +</text>
  <text x="662" y="153" class="sm" text-anchor="middle">AdaLN 调制注入</text>

  <!-- Step 3: Denoise -->
  <rect x="770" y="96" width="130" height="64" rx="8" class="blue"/>
  <text x="835" y="123" class="lbl" text-anchor="middle">3. 后续去噪层</text>
  <text x="835" y="143" class="mono" text-anchor="middle">v_θ(x_t, u_t, t)</text>

  <!-- Arrows -->
  <path d="M130 128H161" class="arrow" marker-end="url(#rad-ar)"/>
  <path d="M310 128H586" class="arrow" marker-end="url(#rad-ar)"/>
  <path d="M237 96V56H351" class="arrow" marker-end="url(#rad-ar)"/>
  <path d="M550 56H662V92" class="arrow" marker-end="url(#rad-ar)"/>
  <path d="M735 128H766" class="arrow" marker-end="url(#rad-ar)"/>
  <path d="M452 186V92" class="dash" marker-end="url(#rad-ar2)"/>
  <text x="462" y="176" class="sm">KL 对齐（仅训练）</text>
</svg>
<figcaption>RAD 单步结构：前 ℓ 层提取特征后由随机策略采样语义表示 u_t（训练时受冻结 DINOv2 加噪特征的 KL 约束，推理时直接由自身策略采样），再归一化压缩并回喂给后续 SiT 层预测速度 v_θ。与 REPA 的关键差别在于多了“第 2 步回喂”。</figcaption>
</figure>

---

## 3. 方法流程与理论框架

### 3.1 变分下界统一“去噪”与“表示对齐”

1. **生成过程（含潜变量 $$u_t$$）**：每一步先采样表示 $$u_t \sim p_\phi(u_t \mid x_t)$$，再在 $$u_t$$ 条件下执行去噪。把 $$u_t$$ 边际化之后，单步转移分布变成**连续高斯混合**，表达能力强于单高斯——论文认为这是它特别适合**少步采样**的原因。
2. **加噪过程（教师表示）**：训练时，把冻结编码器（如 DINOv2）从干净图 $$x_0$$ 提取的特征 $$f_{\text{pre}}(x_0)$$ 按与 $$x_t$$ **相同的插值噪声调度**（$$\alpha_t = 1-t, \sigma_t = t$$）加噪，得到教师分布 $$q(u_t \mid f_{\text{pre}}(x_0))$$。
3. **变分下界（VLB）拆成两项**：
   - **去噪项**：标准 Flow Matching 速度回归损失，区别是去噪器额外以 $$u_t$$ 为条件；
   - **对齐项**：策略 $$p_\phi(u_t \mid x_t)$$ 与教师分布 $$q(u_t \mid f_{\text{pre}}(x_0))$$ 之间的 **KL 散度**（起到信息瓶颈作用）。在高斯同方差假设下，KL 直接退化为均值之间的均方误差——**REPA 恰好是本框架中“不算回喂条件 $$u_t$$”的特例**。
4. **有界权重修正**：理论推导出的对齐权重 $$\text{SNR}(t)/(2\beta^2)$$ 在 $$t \to 0$$ 时发散，实际训练中换成有界权重 $$\lambda_t = \frac{\alpha_t^2}{\alpha_t^2 + \beta^2 \sigma_t^2}$$（再乘 0.5），训练时固定 $$\beta = 1$$。

### 3.2 结构细节与采样机制

- **早注入更好**：消融显示把 $$u_t$$ 注入越浅的层效果越好（SiT-B/2 上 block 2 FID 8.2 > block 4 8.5 > block 6 10.5 > block 8 15.1），因为越早回喂，后面能利用语义信息的层越多。
- **回喂方式**：对 $$u_t$$ 做均值/方差归一化（control norm）→ MLP 压缩成 1 个 token → 通过 AdaLN 风格的 scale-shift 调制注入主干。
- **随机策略 + 推理温度 $$\beta_{\text{inf}}$$（免费提质）**：
  - 论文发现**随机策略显著优于确定性策略**；
  - 采样时每步只采 1 个 $$u_t$$（$$M=1$$），因此**每步仍只需 1 次网络前向（无额外 NFE）**；
  - 推理时略微调小策略尺度 $$\beta_{\text{inf}}$$ 相当于降低采样温度，可以在**不重新训练、不像 CFG 那样多跑一遍无条件前向**的前提下继续拉低 FID。
- **平滑潜空间插值**：取两张真图在低噪声下读出 $$\bar u_A, \bar u_B$$，联合线性插值表示、类别嵌入并球面插值反演噪声，50 步 Euler ODE 无 CFG 即可实现比 REPA 更连贯的姿态/视角过渡。

---

## 4. 实验数据与宣称结果

所有核心对照主要在 **ImageNet 256×256（类条件，无 CFG，FID-50k）** 与 **文生图（无 CFG，FID & GenEval）** 上报告：

### 4.1 关键消融（SiT-B/2，400K 步，无 CFG，FID-50k ↓）

| 配置 | FID-50k ↓ | 相对上一步变化 |
|---|---:|---:|
| REPA（基线，不回喂 $$u_t$$） | 24.4 | — |
| + 把 $$u_t$$ 喂回 denoiser | **12.6** | **−11.8**（最大单步收益） |
| + 调优推理温度 $$\beta_{\text{inf}}$$ | 10.3 | −2.3 |
| + Flow 策略（替代高斯策略） | 8.7 | −1.6 |
| + Control norm + 调制 | 8.2 | −0.6 |
| + 早期注入（block 2, $$p=1$$） | **7.7** | −0.5 |

### 4.2 主结果对照（ImageNet 256×256，无 CFG，80 epochs / 400K 步，250 步 Euler SDE）

| 方法 | B/2 FID ↓ | L/2 FID ↓ | XL/2 FID ↓ | 备注 |
|---|---:|---:|---:|---|
| DiT | 43.5 | 23.3 | 19.5 | 1400 epochs XL/2 为 9.6 |
| SiT | 33.0 | 18.8 | 17.2 | 1400 epochs XL/2 为 8.3 |
| REPA | 24.4 | 10.0 | 7.9 | 200 epochs XL/2 为 6.4 |
| REG | 15.2 | 4.6 | 3.4 | 可与 RAD 叠加 |
| **RAD（本文）** | **7.7**（142M） | **3.9**（472M） | **3.7**（690M） | 仅增约 2–9% 参数 |

- **效率宣称**：相比 SiT-XL/2（7M 步）达到同等 FID 宣称只需 **70× 更少训练迭代**，相比 REPA-XL/2 少 **27×**；少步采样宣称少 **10× 步数**；同等 FID 下参数少 **4.8×**；仅用 10× 更少数据仍领先 REPA。
- **跨编码器鲁棒性**（SiT-B/2）：DINOv2-B (8.5)、DINOv2-L (8.4)、SigLIP-L (8.9) 表现接近。
- **即插即用**：叠加在 REG 上（400K 步），SiT-B/2 FID 从 15.2 → 8.9，SiT-L/2 从 4.6 → 3.9；文生图（无 guidance）XL/2 FID 4.31 → 3.94、GenEval 0.258 → 0.266。

---

## 5. 审慎观察与后续追踪清单

由于论文刚提交且尚未经过同行评审，记录以下几点待核查项：

1. **代码与完整 PDF 待公开**：截至 2026-12-03 项目页标注 `Paper soon / Code soon`，最具冲击力的“70× 训练加速 / 10× 少步数”需等开源代码与第三方复现验证。
2. **主表均为“无 CFG”设定**：无 CFG 下 RAD 相比 REPA 优势巨大（尤其是小模型 B/2 从 24.4 降到 7.7），但实际文生图/视频生成通常开启 CFG；**开启 CFG 后 RAD 相对 REPA / REG 的净增益**，以及在 XL/2 上 REG (3.4) vs RAD (3.7) 的差距，需要看完整论文实验表。
3. **外部编码器依赖与自监督内部对齐**：项目页提到支持外部对齐（DINOv2）与自监督内部对齐（internal alignment），但首页主结果均为 DINOv2；纯内部对齐能保留多少加速比，以及迁移到**视频扩散（3D 时空 token）**时是否同样有效，值得持续关注。
4. **策略温度 $$\beta_{\text{inf}}$$ 的多样性代价**：推理时降低 $$\beta_{\text{inf}}$$ 提升 FID 本质上类似于截断采样（truncation trick）或低温度采样，是否会在高分辨率/复杂构图上牺牲样本多样性，需要看 Precision/Recall 指标。

---

## 6. 个人简评：贡献、可信度与可行性

- **贡献评价（中高，想法非常干净）**：这篇工作最漂亮的地方不是堆复杂模块，而是指出了 REPA 路线里一个事后看显而易见、但之前大家一直没打通的结构断层——既然都花力气去预测对齐 DINOv2 的语义表示了，为什么只拿它算完辅助 loss 就扔掉，而不直接喂回 denoiser？把 $$u_t$$ 写成每步潜变量再推一遍 VLB，把“去噪 + 表示对齐”统一到一个框架里，并且自然引出推理温度 $$\beta_{\text{inf}}$$ 这个零额外 NFE 的旋钮，属于**一针见血型的架构与公式洞察**。
- **方法靠谱度与结果可信度（机理可信，但大倍率宣传要打折看）**：
  - **大方向靠谱**：UC Irvine 的 Stephan Mandt / Kushagra Pandey 课题组在扩散模型与变分推断领域长期深耕，这套 VLB 推导自洽；消融表里每一步增益都呈平滑递进（回喂占 −11.8，其余几项各自 −0.5 到 −2.3），没有来路不明的跳变，且在不同冻结编码器（DINOv2-B/L、SigLIP-L）和叠加 REG 时都稳定有效，说明核心机制大概率是真的。
  - **需要冷静看的地方**：首页大字写着“70× 更少迭代 / 10× 更少步数”，这是在**无 CFG** 且对比老基线（SiT 7M 步）的口径下算出来的；放到同一梯队的 **XL/2 无 CFG** 主表里，RAD（3.7）其实略弱于 REG（3.4），只是在小模型 B/2 上优势特别惊人（7.7 vs 15.2）。换句话说，**它在“小模型 / 少算力 / 无 CFG / 少步数”区间极其亮眼，但并不是在所有规模上全面碾压现有 SOTA**；而且在完整 PDF 和代码放出前，文生图和少步数曲线仍需第三方复现背书。
- **工程与研究可行性（高，低成本易迁移）**：
  - 改动量很小：只需在 DiT/SiT 第 2 层旁挂一个轻量 MLP/Flow 策略头 + 1 个压缩 token 的 AdaLN 调制，参数只多 2–9%，推理不增 NFE，也不挑 ODE/SDE 采样器，拿到开源代码后在现有 DiT/SiT 管线上复现或魔改的门槛很低。
  - 实操需要留意的坑：（1）训练期需要准备/缓存冻结 DINOv2 特征（好在和 REPA 一样可离线预提）；（2）实际业务里往往会开 CFG，$$\beta_{\text{inf}}$$ 和 CFG 叠加时是否会出现过饱和或多样性塌缩，需要自己跑一组 Precision/Recall 验证。

