# 三维资产生成调研（2026-12-01）

内部参考，不发布。写三维生成系列时使用；数字已对照来源核实，未核实的见第 4 节。

调研已经完成。总的结论是：主线已经从"2D 扩散蒸馏"和"多视角生成加重建"，转到"原生 3D latent 加 DiT / flow matching"。原生 3D latent 又分成两支：一支是 vecset（一组不带坐标的 latent 向量），一支是稀疏体素。到 2025–2026 年，纹理也开始直接在 3D latent 里生成。TRELLIS.2 是这条线目前最完整的开源实现，已被 CVPR 2026 接收，并拿了最佳学生论文奖。

下面的数字都对照论文正文、GitHub README 或 HuggingFace / 官方页面核实过。没核实清楚的统一列在第 4 节。

---

# 1. 领域全景

## 1.1 五条技术路线及其演进

**① 2D 扩散蒸馏优化法（2022–2023，历史和前置）**
- 做法：不用 3D 数据，冻结一个文生图扩散模型，用 SDS 损失逐个物体优化 NeRF 或 mesh。
- 代表工作：DreamFusion（SDS）、Magic3D（先粗后精，最后优化 mesh）、ProlificDreamer（VSD 把 3D 参数看成一个分布，SDS 是它的 Dirac 特例）。
- 优点：不需要 3D 数据。
- 缺点：慢，一个物体要几十分钟到数小时；颜色过饱和、过平滑；会出现多面 Janus 问题；几何质量差。

**② 多视角扩散加前馈重建（2023–2024）**
- 做法分两步：先把 2D 扩散模型微调成能一次生成多张一致视角图的模型（Zero123 → Zero123++ / MVDream / SyncDreamer / Wonder3D）；再用 LRM 类前馈网络把多视角图重建成 3D（InstantMesh、LGM、CRM）。
- 优点：几秒出结果，能借用 2D 先验，纹理好。
- 缺点：几何质量受限于多视角图之间的一致性，细节和背面容易出错。
- 和博客已有文章的关系：已有的 Triplane / LRM 文章正好覆盖了这条线的重建部分。

**③ 原生 3D latent 生成（2023 年奠基，2024–2026 年成为主流，本系列重点）**
- 做法：先用 VAE 把 3D 形状压到 latent，再在 latent 上训练 DiT（扩散或 rectified flow）。
- 按 latent 的形状分为四支：
  - **Vecset（无结构的 latent 集合）**：3DShape2VecSet → Michelangelo → CLAY → Dora → Hunyuan3D 2.0/2.1、TripoSG、Step1X-3D、Seed3D。输入点云，输出 SDF 或 occupancy，再用 Marching Cubes 取出 mesh。压缩率高、架构简单，但 latent 没有空间位置，细节受 token 数限制。
  - **Triplane**：Direct3D（NeurIPS 2024）。
  - **稀疏体素 / 结构化 latent**：TRELLIS（SLAT）→ Direct3D-S2、SparseFlex、Sparc3D → TRELLIS.2（O-Voxel）。latent 带有空间坐标，分辨率可以到 1024³–1536³，局部可以编辑；代价是要两阶段生成，先出稀疏结构再出 latent。
  - **混合**：LATTICE 的 VoxSet，把 vecset 的 token 锚定在体素上，并加入 RoPE 位置编码。
- 2026 年的新动向：
  - Direct3D-V3（SIGGRAPH Asia 2026）直接去掉 VAE，在 SDF 体素上做"latent-free"扩散。
  - Filigree3D、Hi3D 3.0 把分辨率推到 2048³。
  - Pixal3D 改用像素对齐的反投影来注入图像条件，替代 cross-attention。

**④ 自回归 mesh 生成（拓扑接近艺术家手工）**
- 做法：把 mesh 的顶点和面序列化成 token，用 GPT 式模型逐个生成。
- 代表工作：PolyGen → MeshGPT → MeshAnything / V2 → BPT → Meshtron → DeepMesh → Hunyuan3D-PolyGen。
- 优点：输出低面数、布线规整的 mesh，更接近手工建模。
- 缺点：面数上限受序列长度限制，生成稳定性差。
- 实际用法：现在主要当"重拓扑器"，以路线 ③ 生成的稠密 mesh 采样出的点云为条件。

**⑤ 纹理 / PBR 生成**，按时间顺序：
1. 投影加补画：TEXTure、Text2Tex。
2. 多视角同步：SyncMVD。
3. 直接在 UV 空间生成：Paint3D、TEXGen。
4. 以几何为条件的多视角扩散，再烘焙到贴图：Hunyuan3D-Paint、MV-Adapter、RomanTex、MaterialMVP，后来加上 PBR 通道。
5. 原生 3D 材质 latent：TRELLIS.2 第三阶段、Lafite、TaoTex、SUPRA-Tex。

## 1.2 几何和纹理分开做，还是一起做

| 方式 | 代表 | 特点 |
|---|---|---|
| 分开：先出白模，再用多视角扩散贴图 | CLAY、Hunyuan3D 2.x、Step1X-3D、Seed3D、TripoSG（只做几何） | 能复用 2D 先验，也能给现有 mesh 贴图；但要烘焙、补洞、去光照，可能有接缝 |
| 同一 latent 联合生成 | TRELLIS（SLAT 同时编码几何和外观，可解码为 3DGS / RF / mesh） | 外观质量好；但导出 GLB 时还要把 3DGS 外观烘焙到 mesh 上 |
| 同一空间、分阶段生成 | TRELLIS.2（几何 latent 和材质 latent 分开，但都在 O-Voxel 空间且对齐） | 不需要视角相关的后处理，直接得到 PBR；第三阶段可单独当贴图模型用 |

---

# 2. 核心工作详细笔记

## 2.1 TRELLIS（Structured 3D Latents，SLAT）

- **论文**：*Structured 3D Latents for Scalable and Versatile 3D Generation*，Xiang 等，微软亚洲研究院、清华、中科大。[arXiv:2412.01506](https://arxiv.org/abs/2412.01506)，CVPR 2025 Spotlight。代码 [microsoft/TRELLIS](https://github.com/microsoft/TRELLIS)，MIT 协议（修改过的 FlexiCubes 子模块用 NVIDIA 的协议）。
- **一句话**：在表面经过的稀疏体素上挂局部 latent，同时编码几何和外观；一个 latent 可以用不同的解码器解成 3DGS、辐射场或 mesh。

**表示和大小**
- \(z=\{(z_i,p_i)\}_{i=1}^L\)，网格分辨率 \(N=64\)，平均活跃体素 \(L\approx 20\text{K}\)，latent 通道 \(C=8\)。
- 消融实验：64³×8 通道的 PSNR 是 32.74；32³ 即使用 64 通道也只有 31.85。

**编码器**
- 每个资产渲染 150 张图，提取 DINOv2 特征图；每个活跃体素投影到各视角取特征，再求平均，得到 \(f_i\)。
- sparse VAE 的编码器和解码器都是 transformer：体素序列化，加正弦位置编码，用 3D shifted window attention（8³ 的窗口，偏移 (4,4,4)），QK 做 RMSNorm，加 KL 约束。

**三种解码器**
- 3DGS：每个体素解出 K 个高斯，位置用 \(p_i+\tanh(o)\) 限制在体素附近。
- 辐射场：每个体素输出一个局部的 CP 分解体积。
- Mesh：两层稀疏卷积上采样到 256³（每个体素对应 4³ 的子网格），输出 FlexiCubes 参数（45 维权重加 8 个角点 SDF），提取零等值面，用深度和法线渲染做监督。
- 训练方式：编码器和 3DGS 解码器端到端训练；其他解码器在冻结编码器后单独训练。

**两阶段生成，都用 rectified flow 和 CFM 目标**
1. 稀疏结构：把 64³ 的二值占据网格用 3D 卷积 VAE 压到 16³×8 通道（解码按二分类训练，用 Dice loss）。然后用一个 dense DiT（\(G_S\)）生成这个 16³ 网格。
2. 局部 latent：\(G_L\) 先用稀疏卷积把 2³ 邻域打包成一个 token 以缩短序列，经过 transformer，再上采样并接 skip 连接。
- 时间步用 adaLN 注入；条件用 cross-attention 注入，文本用 CLIP，图像用 DINOv2。

**数据和训练**
- 约 50 万个资产，来自 Objaverse(XL)、ABO、3D-FUTURE、HSSD；caption 用 GPT-4o 生成；已公开为 TRELLIS-500K。
- 三个模型规模：342M / 1.1B / 2B。XL 版用 64 张 A100（40G）、batch 256 训练 40 万步。推理时 CFG=3，50 步。

**关键数字和开源情况**
- 重建（Toys4K）：PSNR 32.74，CD 0.0083，F-score 0.9999。
- 开源权重：TRELLIS-image-large（1.2B）、text-base / large / xlarge。
- 编辑能力：固定稀疏结构、只重跑第二阶段，可以生成"细节变体"；在第一、二阶段都套用 RePaint，可以做区域编辑。

## 2.2 TRELLIS.2（O-Voxel）

- **论文**：*Native and Compact Structured Latents for 3D Generation*，Xiang、Chen 等，微软研究院、清华、中科大。[arXiv:2512.14692](https://arxiv.org/abs/2512.14692)（2025-12-16），[CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Xiang_Native_and_Compact_Structured_Latents_for_3D_Generation_CVPR_2026_paper.html)，[CVPR 2026 最佳学生论文](https://tc.computer.org/tcpami/awards/cvpr-paper-awards/)。
- 代码和权重：[GitHub](https://github.com/microsoft/TRELLIS.2)、[HF TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B)，MIT 协议；推理代码、4B 权重、贴图代码、训练代码都已放出；需要 ≥24GB 显存的 GPU。

**相对 TRELLIS 的三个改动**
1. latent 从原生 3D 数据编码，不再依赖多视角 DINOv2 特征和纯渲染监督。
2. 用 O-Voxel 替代基于等值面场（SDF / FlexiCubes）的几何表示，能处理开放曲面、非流形和封闭内部结构。
3. 外观从 RGB 换成 PBR，并且直接在 3D 里生成。

**O-Voxel（"field-free"的稀疏体素）**
- 每个活跃体素存 \((f^{shape}_i, f^{mat}_i, p_i)\)。
- 几何部分是 Flexible Dual Grid，思路来自 Dual Contouring，但不使用任何场：
  - 直接用 mesh 判断哪些体素边和表面相交（存 3 个方向的相交 flag \(\delta\in\{0,1\}^3\)）。
  - 用解析求出的 Hermite 数据（交点和法线）解一个 QEF，得到对偶顶点 \(v\)。QEF 在原始 DC 的平面距离项之外，加了"靠近 mesh 边界边"项（为了开放曲面）和"靠近交点均值"的正则项。
  - 每个四边形面有分裂权重，决定怎么切成两个三角形。
- 材质部分每个体素 6 个通道：base color（3）、metallic、roughness、opacity。
- 双向转换很快：mesh → O-Voxel 单 CPU 不到 10 秒；O-Voxel → 带贴图的 mesh 在 CUDA 上不到 100ms，材质通过三线性插值得到。

**SC-VAE（Sparse Compression VAE）**
- 全稀疏卷积的 U 形网络，没有 transformer。
- 稀疏残差自编码：把 DC-AE 的 space-to-channel 无参捷径搬到稀疏体素上。
- 上采样时提前剪枝：每次上采样前先预测 8 个子体素中哪些是活跃的。
- 残差块是 ConvNeXt 风格：一层卷积加一个宽的 point-wise MLP。
- 空间下采样 16 倍：1024³ 的资产编码成约 9.6K 个 token，latent 维度 32（论文表 1 写 306K 维 ÷ 9.6K ≈ 32，训练配置名为 `f16c32`）。
- 几何和材质用两个 VAE，材质 VAE 以几何 VAE 的细分结构为条件。
- 训练分两段：先在低分辨率直接回归 O-Voxel（v 用 MSE，δ 和剪枝 mask 用 BCE，材质用 L1，加 KL）；再在高分辨率加渲染损失（mask / 深度 / 法线的 L1，法线额外加 SSIM 和 LPIPS）。

**三阶段生成**
1. 稀疏结构。
2. 几何 latent。
3. 材质 latent，以图像和几何 latent 为条件。
- 每个 DiT 约 1.3B（宽 1536，30 层，12 头，MLP 宽 8192），三个加起来约 4B。
- 用的是 vanilla DiT：AdaLN-single 加 RoPE，去掉了 TRELLIS 的卷积打包和 skip 连接。图像条件改用 DINOv3-L。
- 训练分辨率逐步提高：输出 512³（latent 32³）→ 1024³（latent 64³），条件图从 512 提到 1024。

**数据和训练**
- VAE 用 TRELLIS-500K 中带 PBR 的子集，16 张 H100、batch 128。
- 生成模型用约 80 万个资产（加入了 TexVerse），每个资产渲染 16 个视角；32 张 H100、batch 256。

**推理**
- H100 上 512³ / 1024³ / 1536³ 分别约 3s / 17s / 60s。
- 1536³ 是级联得到的：把生成的 1024³ O-Voxel 降采样成 96³ 的稀疏结构，再跑一遍第二阶段。

**关键数字**
- 重建（Toys4K，1024³）：用 9.6K token 时 Normal PSNR 43.11，TRELLIS 是 30.29。
- 生成：CLIP 0.894，ULIP-2 0.477，Uni3D 0.436；约 40 人的用户研究中偏好率 66.5%，Hunyuan3D 2.1 是 13.3%。

**自述局限**
- 小于体素的细节会走样，比如两个很近的平行面落在同一体素里。
- 偶尔有小洞。
- 没有部件语义。

## 2.3 3DShape2VecSet

- **论文**：Zhang、Tang、Nießner、Wonka，KAUST 和 TU Munich。[arXiv:2301.11445](https://arxiv.org/abs/2301.11445)，SIGGRAPH 2023（ACM TOG 42(4)）。代码 [1zb/3DShape2VecSet](https://github.com/1zb/3DShape2VecSet)。
- **一句话**：把 RBF 或 3DILG 那种"核回归插值"里的显式锚点坐标拿掉，换成 cross-attention。形状就变成一组定长 latent，查询点对这组 latent 做 cross-attention 得到 occupancy。

**结构**
- 编码器：输入点云（2048 点），对一组 query 做 cross-attention。query 有两种：可学习 query，或从输入点 FPS 下采样得到的 point query；后者效果更好，也是后续工作普遍采用的。
- KL 瓶颈：把通道从 C 压到 \(C_0\)，推荐 \(C_0=32\)，\(M=512\) 个 latent。
- 解码器：self-attention 之后，查询点做 cross-attention，再接线性层输出 occupancy。
- 生成：用 EDM 训练集合去噪网络（self-attention 加 cross-attention 条件）。
- 消融结论：减小 \(C_0\) 比减少 latent 数 M 损失小；\(C_0=64\) 时生成反而变差。

**数据和应用**
- ShapeNet-v2（55 类）。
- 条件生成：类别、BERT 文本、ResNet-18 图像、部分点云补全。

## 2.4 CLAY

- **论文**：Zhang、Wang 等，上海科技大学和 Deemos（Rodin 背后的公司）。[arXiv:2406.13897](https://arxiv.org/abs/2406.13897)。会议应为 SIGGRAPH 2024（TOG），见第 4 节。
- **一句话**：第一个把 vecset 加 DiT 扩到 1.5B、在数十万资产上训练的工作，几何和 PBR 材质分开生成。

**VAE**
- 输入 \(N\in\{2048,4096,8192\}\) 个表面点，随机选，相当于多分辨率训练。
- latent 为 \(L\times 64\)，\(L=N/4\)。
- 解码器 24 层 self-attention 加 cross-attention，输出 occupancy。宽 512，8 头，共 82M。

**DiT**
- 24 层纯 transformer；文本条件用 CLIP-ViT-L/14，通过 cross-attention 注入。
- latent 长度逐步增加：512 → 1024 → 2048。
- DDPM 1000 步、cosine 调度、zero terminal SNR、v-prediction。
- 训了 227M 到 1.5B 五个规模，训练过程中逐步加宽、加头。
- 推理 100 步，在 512³ 网格上查询 occupancy，再用 Marching Cubes 取 mesh，之后用现成工具转四边形面。

**数据**
- 从 ShapeNet 和 Objaverse 筛出 52.7 万个物体，用 GPT-4V 做标注。
- watertight 化：先算 UDF，再按"从所有方向都被遮挡"的可见性规则判定内部点。

**材质**
- 把 MVDream 改成同时输出 diffuse、roughness、metallic 的多视角扩散，4 个视角，用 ControlNet 接法线条件。
- 训练数据是 Objaverse 中 4 万多个带 PBR 的物体。

**可控条件**
- 支持图像（DINOv2-Giant，adapter 352M）、体素、多视角图、点云、bbox 等。
- 训练开销没写在 CLAY 原文里：TripoSG 论文转述，CLAY 的 1.5B 文本模型用了 256 张 A800 训练 15 天，图像条件部分训了约 8 小时。

**开源**：没有找到权重发布，只以 Rodin 商用产品形式提供。

## 2.5 Hunyuan3D 2.0 / 2.1 / 2.5 / 3.0

**2.0**（腾讯混元，[arXiv:2501.12202](https://arxiv.org/abs/2501.12202)，[代码](https://github.com/Tencent-Hunyuan/Hunyuan3D-2)）

- ShapeVAE：
  - 用 vecset。输入是均匀采样点加上在棱角处重要性采样的点（都带法线）。
  - 两组点分别做 FPS 得到 point query，拼接后经 cross-attention 和 self-attention 编码，加 KL。
  - 解码器先过 self-attention，再用 3D 网格点做 perceiver 查询，输出 SDF，最后 Marching Cubes。
  - token 长度可变，发布版最长 3072。
- DiT：
  - 仿 FLUX 的 double / single stream 结构。latent 不加位置编码，因为 vecset 的 token 和空间位置没有固定对应。
  - 条件用 DINOv2-Giant，输入 518×518，图像先去背景并居中。
  - flow matching。
- Hunyuan3D-Paint：
  - 先用去光照模型（delight）把输入图转成均匀白光下的样子。
  - 多视角生成基于 SD2.1：参考图分支（reference-net）冻结原始 SD2.1 权重，时间步固定为 0。
  - 几何条件：canonical 法线图和 CCM 先过 VAE，再和噪声在通道上拼接；视角用可学习的 embedding。
  - 训练时从 44 个视角里随机取 6 个（view dropout），推理时可以用很多视角。
  - 推理时贪心选 8–12 个视角，每张图做超分，烘焙到 UV 后，用顶点传播把没覆盖到的地方补上。
- 权重：DiT 1.1B、Paint 1.3B、Delight 1.3B；mini 版 0.6B，多视角版 1.1B；另有 Turbo / Fast 蒸馏版和 FlashVDM 加速。
- Studio 平台里还有低面数风格化和自动绑定（用 GNN 预测骨骼和蒙皮）。

**2.1**（[arXiv:2506.15442](https://arxiv.org/abs/2506.15442)，[代码](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)）

- 第一次连训练代码和 VAE 编码器一起开源。
- 形状数据：论文写 10 万+，来自 ShapeNet、ModelNet40、Thingi10K、Objaverse。贴图数据：从 Objaverse(XL) 人工筛出 7 万+。
- DiT：21 层，skip 连接用维度拼接实现，图像走 cross-attention，加了 MoE 层。
- Paint 改成 PBR，输出 albedo 和 MR（metallic-roughness）两路：
  - spatial-aligned multi-attention：把 albedo 分支的参考注意力输出直接传给 MR 分支。
  - 3D-aware RoPE。
  - 光照不变训练。
- 协议：Tencent Hunyuan 3D 2.1 Community License，**不适用于欧盟、英国和韩国**，月活超过 100 万的产品需要另行申请。

**2.5 / 3.0**

- 2.5（[arXiv:2506.16504](https://arxiv.org/abs/2506.16504)）：
  - 形状模型换成 LATTICE，报告称最大 10B。
  - 贴图：多视角 PBR，给各材质通道加可学习 embedding；各通道共用 basecolor 分支算出的注意力 mask；先 512 训练再做 zoom-in 训练，推理用 768。
  - 不开源。
- LATTICE（[arXiv:2512.03052](https://arxiv.org/abs/2512.03052)，项目页写"Hunyuan3D 2.5 和 3.0 背后的基础模型"）：
  - VoxSet：vecset 的 query 换成体素中心（训练时加抖动），token 因此有位置，可以加 RoPE。
  - 两阶段：先用现成模型（如 Hunyuan3D-2、TRELLIS）得到粗 mesh 并体素化，再生成 VoxSet。
  - 模型从 0.6B 到 4.5B；训练到 6144 个 token，测试时可以加到 30720 个；2B 版本在 64 张 GPU 上不到 24 小时训完。
  - 没找到公开权重。
- [Hunyuan3D 3.0](https://cgworld.jp/flashnews/01-202509-Hunyuan3D-30.html)（2025-09-16）：官方称 1536³ 几何分辨率、36 亿体素，只有 API。
- 其他相关：
  - [Hunyuan3D-Omni](https://arxiv.org/abs/2509.21245)：基于 2.1，3.3B，可接点云、体素、bbox、骨骼姿态作为条件。
  - [Hunyuan3D-PolyGen](https://mp.weixin.qq.com/s/l12y2IPExhvz2fvUJPm-tw)：自回归 mesh，见 2.8 节。

## 2.6 TripoSG

- **论文**：Li 等，VAST（Tripo）。[arXiv:2502.06608](https://arxiv.org/abs/2502.06608)，[代码](https://github.com/VAST-AI-Research/TripoSG)。

**VAE**
- vecset，用 FPS 下采样的 point query；每个样本输入 20,480 个带法线的表面点。
- 输出 TSDF 而不是 occupancy，理由是 occupancy 会产生阶梯状走样。
- 损失：SDF + 表面法线余弦损失（权重 10）+ eikonal（0.1）+ KL（0.001）。
- 编码器 8 层，解码器 16 层；token 数在 {512, 2048} 里多分辨率训练，C=64。因为没有位置编码，可以直接外推到 4096 个 token。
- watertight 化：在 512³ 上算 UDF，用阈值 3/512 做 Marching Cubes。

**生成器**
- rectified flow，时间步用 logit-normal 采样。
- DiT 加 U-ViT 式的长 skip：2N+1 个 block，N=10，宽 2048，16 头，约 1.5B。
- 每个 block 有两路 cross-attention：CLIP-ViT-L/14 提供全局特征，DINOv2-L 提供局部特征。
- 扩展版：在最后 6 个 decoder block 加 MoE（8 个专家选 top-2，再加 1 个共享专家），参数到约 4B，token 到 4096。

**数据和训练**
- 从约 1000 万个 Objaverse(XL) 和 ShapeNet 资产中处理出 200 万个高质量样本，最后阶段只用其中 100 万个。
- 160 张 A100，约 3 周。

**开源**：放出的是 1.5B、2048 token 版本，外加一个 512 token 的 scribble 版；4B 版本没有发布。

## 2.7 其他重要的几何工作

| 工作 | 机构 / 出处 | 表示和要点 | 开源 |
|---|---|---|---|
| [Dora](https://arxiv.org/abs/2412.17808) | CVPR 2025 | 按二面角检测棱边，在棱边上加采样点（SES）；均匀点和棱边点各走一路 cross-attention；用 1,280 个 code 达到 XCube 用 1 万多个 code 的重建水平 | 有 |
| [Direct3D](https://arxiv.org/abs/2405.14832) | DreamTech / 南京大学，NeurIPS 2024 | 点云编码成 triplane latent，CNN 上采样后输出 occupancy；DiT 同时注入像素级和语义级图像条件 | — |
| [Direct3D-S2](https://arxiv.org/abs/2505.17412) | 同上，2025 | 稀疏 SDF 的 VAE 输入和输出格式对称（f=8，16 通道）；Spatial Sparse Attention 在 1024³ 下比 FlashAttention-2 前向快 3.9 倍、反向快 9.6 倍；用 45.2 万个资产，8 张 A100 训练 | 有 |
| [SparseFlex / TripoSF](https://arxiv.org/abs/2503.21732) | VAST | 稀疏化的 FlexiCubes，分辨率 1024³，只用渲染损失；按视锥分段训练；能表示开放曲面 | 放出 VAE |
| [Sparc3D](https://arxiv.org/abs/2505.14521) | 南洋理工 / Math Magic | Sparcubes：flood-fill 定符号，再优化形变和渲染损失，30 秒内把 mesh 转成 1024³ 的 watertight 表示；VAE 全部用稀疏卷积 | 后续有 Hi3D v1.0 |
| [Step1X-3D](https://arxiv.org/abs/2505.07747) | 阶跃星辰 | vecset 加 Dora 的 SES 和双 cross-attention，TSDF；FLUX 的 MMDiT 改成处理 1D latent；用 LoRA 做标签控制；贴图用 MV-Adapter（SDXL，768 分辨率）加纹理空间同步；从 500 多万资产中筛出 200 万 | Apache-2.0，几何 1.3B、贴图 3.5B，公开 80 万个资产 uid |
| [Seed3D 1.0](https://arxiv.org/abs/2510.19944) | 字节 Seed | vecset VAE（TSDF，256–4096 个 token）加 1.5B FLUX 式 DiT；贴图依次是多视角生成、PBR 分解、UV 空间补洞的 DiT；可导入 Isaac Sim | 只有火山引擎服务 |
| [SAM 3D Objects](https://arxiv.org/abs/2511.16624) | Meta | 在 TRELLIS 两阶段框架上同时预测物体姿态和场景布局；几何模型 1.2B（MoT 结构，64³），纹理加细化模型 600M；用"人加模型在环"的方式标注真实图片数据 | [代码](https://github.com/facebookresearch/sam-3d-objects) |
| [FaithC](https://arxiv.org/abs/2511.04029) | 2025 | 和 O-Voxel 思路相近，不用等值面，直接从 mesh 取锚点再连接；可到 2048³ | — |
| [Pixal3D](https://arxiv.org/abs/2605.10922) | 腾讯 ARC，SIGGRAPH 2026 | 把多尺度图像特征沿像素射线反投影进 3D 体积，替代 cross-attention；有基于 TRELLIS.2 骨干的版本 | [代码](https://github.com/tencentarc/pixal3d) |
| [Direct3D-V3](https://arxiv.org/abs/2611.26511) | SIGGRAPH Asia 2026 | 不用 VAE，直接在 TSDF 体素上做 flow matching（预测 \(x_0\)）；先由粗 mesh 给出表面 patch，只在这些 patch 上算 | MIT，[代码](https://github.com/DreamTechAI/Direct3D-V3) |
| [Filigree3D](https://arxiv.org/abs/2609.34900) / [Hi3D 3.0](https://arxiv.org/abs/2610.11685) | 2026 | 分辨率到 2048³；Hi3D 3.0 的序列长度到 30 万个 token | 未确认 |

**怎么从表示里取出 mesh**

| 方法 | 用在哪里 | 特点 |
|---|---|---|
| Marching Cubes | vecset 系（CLAY、Hunyuan、TripoSG、Step1X）、Direct3D-V3 | 需要 watertight 的训练数据，棱角会被磨圆 |
| FlexiCubes / DMTet | TRELLIS 的 mesh 解码器、InstantMesh、CRM、SparseFlex | 可微，可以用渲染损失训练 |
| Dual Contouring / Dual MC | TRELLIS.2 的 Flexible Dual Grid、Seed3D 的 remesh 流程、Sparc3D | 能保留尖锐边 |

**数据预处理的一个通病**：常见做法是先算 UDF，减去一个偏移量变成"伪 SDF"，再做 MC，结果得到双层表面，只好保留最大连通块。Sparc3D 论文专门批评了这一点：有效分辨率减半，小部件会被丢掉。

## 2.8 自回归 mesh 生成

| 工作 | 出处 | tokenization | 面数上限 |
|---|---|---|---|
| [PolyGen](https://proceedings.mlr.press/v119/nash20a/nash20a.pdf) | DeepMind，ICML 2020 | 先生成顶点、再生成面（指针网络），8-bit 量化 | ≤800 个顶点 |
| [MeshGPT](https://arxiv.org/abs/2311.15475) | TUM，CVPR 2024 | GraphSAGE 编码每个面，按顶点做残差向量量化，每个面 6 个 token，上下文 4608 | <800 面（ShapeNet 中 28,980 个形状） |
| [MeshAnything](https://arxiv.org/abs/2406.10163) | 2024 | 以稠密 mesh 采样的点云为条件，相当于"把模型 mesh 重新布线" | <800 面 |
| [MeshAnything V2](https://github.com/buaacyw/meshanythingv2/) | 2024 | Adjacent Mesh Tokenization：通常每个新面只需输出 1 个新顶点，序列长度约减半 | <1600 面 |
| [BPT](https://arxiv.org/abs/2411.07025) | CVPR 2025 | 顶点改写成 (block, offset) 索引，相邻面合成 patch，序列缩短约 75% | >8K 面 |
| [Meshtron](https://arxiv.org/abs/2412.09548) | NVIDIA | hourglass transformer，截断序列训练，推理用滑动窗口，1.1B | 64K 面，坐标量化 1024 级 |
| [DeepMesh](https://www.openaccess.thecvf.com/content/ICCV2025/papers/Zhao_DeepMesh_Auto-Regressive_Artist-mesh_Creation_with_Reinforcement_Learning_ICCV_2025_paper.pdf) | ICCV 2025 | 改进 BPT 以支持高分辨率（压缩约 72%），用 DPO 对齐偏好 | 30K 面，量化 512 级 |
| [Hunyuan3D-PolyGen](https://mp.weixin.qq.com/s/l12y2IPExhvz2fvUJPm-tw) | 腾讯，2025-07 | BPT 平均每面 2.3 个 token，加强化学习后训练；1.5 版直接生成四边形面 | 2 万面以上（产品，无论文） |

**和稠密 mesh 的区别**
- 路线 ③ 用 Marching Cubes 得到的 mesh 动辄几十万面，三角形大小均匀，布线和语义无关。
- 自回归方法按物体结构分配面数，布线规整，更适合 UV 展开和绑定；代价是一旦出错整个生成就失败，面数也受序列长度限制。

## 2.9 纹理与 PBR

**投影加补画**
- [TEXTure](https://arxiv.org/abs/2302.01721)（SIGGRAPH 2023）：用 depth-to-image 模型逐个视角画，按 keep / refine / generate 三类区域控制哪里保留、哪里重画、哪里新画。
- [Text2Tex](https://arxiv.org/abs/2303.11396)（ICCV 2023）：用带深度条件的 inpainting 模型，分 4 类区域，自动选下一个视角。

**多视角同步**
- [SyncMVD](https://arxiv.org/abs/2311.12891)：每一步去噪时，把各视角 latent 投到 UV 空间混合，再投回去，让各视角从一开始就保持一致。

**直接在 UV 空间生成**
- [Paint3D](https://arxiv.org/abs/2312.13913)（CVPR 2024）：先得到粗贴图，再在 UV 空间补全并超分，输出 2K、不带光照的贴图。
- [TEXGen](https://cvmi-lab.github.io/TEXGen/)（SIGGRAPH Asia 2024）：700M 的 UV 空间扩散模型，交替使用 UV 卷积和点云注意力。

**以几何为条件的多视角扩散，再烘焙**
- [MV-Adapter](https://arxiv.org/abs/2412.03632)（ICCV 2025）：给 SDXL 加 adapter，768 分辨率。贴图评测中 FID 27.28，SyncMVD 是 36.13；耗时 33 秒。
- Hunyuan3D-Paint 2.0 / 2.1：见 2.5 节。
- [RomanTex](https://openaccess.thecvf.com/content/ICCV2025/html/Feng_RomanTex_Decoupling_3D-aware_Rotary_Positional_Embedded_Multi-Attention_Network_for_Texture_ICCV_2025_paper.html)（ICCV 2025）：3D-aware RoPE，解耦的多注意力，几何相关的 CFG。
- [MaterialMVP](https://openaccess.thecvf.com/content/ICCV2025/html/He_MaterialMVP_Illumination-Invariant_Material_Generation_via_Multi-view_PBR_Diffusion_ICCV_2025_paper.html)（ICCV 2025）：albedo 和 MR 两路生成并保持对齐，加一致性正则训练，追求光照不变。

**原生 3D 材质（2026 年的趋势）**
- TRELLIS.2 第三阶段（也可单独当贴图模型用）。
- [Lafite](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Lafite_A_Generative_Latent_Field_for_3D_Native_Texturing_CVPR_2026_paper.html)（CVPR 2026）：稀疏 latent 颜色场。
- [TaoTex](https://arxiv.org/abs/2609.34934)。
- [SUPRA-Tex](https://arxiv.org/html/2610.22352)：先用 2D 模型预测参考视角的 PBR，投影进 TRELLIS.2 的材质 latent，作为"观测"，再补全其余表面。
- 另有走多视角路线的 [UltraTex](https://arxiv.org/abs/2611.24941)：引入 VLM 提供材质语义来预测 MR。

**工程上的共同难点**
- 去光照，即 albedo 和光照的解耦。
- 自遮挡区域没有视角覆盖，需要 UV inpainting：Hunyuan 用顶点传播，Seed3D 用 UV 空间 DiT，MV-Adapter 用 LaMa。
- 烘焙时按入射角加权混合各视角。
- 接缝。

## 2.10 部件、可编辑（简要）
- [PartCrafter](https://arxiv.org/abs/2506.05573)：基于 TripoSG，每个部件一组 latent，用层级注意力兼顾部件内部和部件之间。
- [HoloPart](https://arxiv.org/abs/2504.07943)：先用现有方法分割，再把被遮挡的部件补全（amodal 补全）。
- [OmniPart](https://arxiv.org/abs/2507.06165)：先用自回归模型规划各部件的 bbox，再在 TRELLIS 的体素 latent 里生成各部件。
- [PartPacker](https://arxiv.org/abs/2506.09980)：NVIDIA，把部件分装进两个互补的体积。
- [X-Part](https://arxiv.org/abs/2509.08643)：腾讯，用 bbox 作提示，加点级语义特征来分解部件。
- TRELLIS 系还支持 RePaint 式的局部编辑。

## 2.11 和作者方向相关：怎样变成可动画资产

**重拓扑 / 减面**
- 自回归 mesh 模型被当作重拓扑器用：MeshAnything、Hunyuan3D-PolyGen。
- 传统工具：CLAY 用现成工具和 Blender 转四边形面。
- TRELLIS.2 的 `to_glb` 自带 remesh、减面和 UV 展开（基于 CuMesh）。

**UV 展开**
- [PartUV](https://arxiv.org/abs/2511.16659)：专门针对 AI 生成的、凹凸不平的 mesh，基于 PartField 的部件分解，图块更少。
- [SeamGPT](https://arxiv.org/abs/2506.18017)：自回归预测切缝；训练时刻意过滤掉了 AI 生成的 mesh。
- [ArtUV](https://arxiv.org/html/2509.20710)。

**自动绑定**
- [MagicArticulate](https://arxiv.org/abs/2502.12135)：CVPR 2025，Articulation-XL 数据集 3.3 万+，自回归生成骨架，蒙皮权重用扩散。
- [UniRig](https://arxiv.org/abs/2504.12451)：Skeleton Tree Tokenization，Rig-XL 数据集 1.4 万+。
- [RigAnything](https://arxiv.org/abs/2502.09615)：关节按 BFS 排序后自回归生成，位置用扩散预测，不依赖模板。
- [Puppeteer](https://arxiv.org/abs/2508.10898)：Articulation-XL2.0 共 5.94 万；绑定后用生成视频驱动动画。
- [Make-It-Animatable](https://arxiv.org/abs/2411.18197)：CVPR 2025，只针对人形，1 秒内完成；v2 换成 Hunyuan3D 2.1 的 ShapeVAE 作骨干。
- 现状：MagicArticulate 自己承认在粗糙 mesh 上效果差；从"生成"到"可动画"之间仍然有明显缺口。
- **建议这部分作为系列的边界**：系列最后一篇只做综述，详细内容链到你已有的蒙皮文章。

## 2.12 数据与评测

**数据**
- [Objaverse](https://openaccess.thecvf.com/content/CVPR2023/papers/Deitke_Objaverse_A_Universe_of_Annotated_3D_Objects_CVPR_2023_paper.pdf)：81.8 万个（CVPR 2023）。
- [Objaverse-XL](https://proceedings.neurips.cc/paper_files/paper/2023/file/70364304877b5e767de4e9a2a511be0c-Paper-Datasets_and_Benchmarks.pdf)：1020 万个（NeurIPS 2023 D&B）。
- ShapeNet 5.1 万个；另有 ABO、3D-FUTURE、HSSD、TexVerse。
- 评测集 Toys4K 不在上述训练集里。
- 公开的清洗结果：TRELLIS-500K、Step1X-3D 公开的 80 万个 uid。

**清洗手段**
- 美学评分加 VLM 分类（Seed3D）。
- 贴图质量检查：HSV 直方图；单层面检测：用 CCM（Step1X-3D）。
- watertight 化：UDF + MC、flood fill、Dual MC。

**指标**
- 重建：Chamfer、F-score、法线 PSNR / LPIPS；Dora-bench 专门评棱边重建。
- 生成：
  - FD / KD，特征分别用 Inception、DINOv2、点云。
  - CLIP score：渲染图和输入图的相似度。
  - ULIP-2 / Uni3D：mesh 采样 1 万个带颜色的点，和输入图或文本算相似度。
  - CMMD。
  - 用户研究：Hunyuan3D 2.0 是 50 人、300 个样例；TRELLIS.2 约 40 人、100 张图。
- 多篇论文（如 Hunyuan3D 2.5）都承认 ULIP / Uni3D 这类指标反映不出真实差距。

---

# 3. 写成博客的建议

**结论**：写一篇装不下。建议 6 篇主文，加 1 篇可选附录。

第 2 篇我建议单独写"怎么从 3D 表示里取出 mesh"。vecset 和稀疏体素两条线都依赖它，你已有的 NeRF / 3DGS / 体素文章也没有覆盖这部分。

| # | 主题 | 覆盖工作 | 衔接已有文章 | 篇幅（中文字） |
|---|---|---|---|---|
| 1 | 全景，以及从 SDS 到多视角重建 | DreamFusion、VSD、Magic3D；Zero123/++、MVDream、SyncDreamer、Wonder3D；InstantMesh、LGM、CRM | NeRF、3DGS、Triplane/LRM、扩散 | 8–10k |
| 2 | 从场到 mesh：SDF、watertight 化与表面提取 | MC、DC/QEF、DMTet/FlexiCubes、UDF 双层问题、Sparcubes、O-Voxel 的 dual grid、FaithC | 体素/哈希网格 | 6–8k |
| 3 | Vecset 路线 | 3DShape2VecSet → CLAY → Dora → Hunyuan3D 2.0/2.1 → TripoSG → Step1X/Seed3D → LATTICE（VoxSet） | VAE、DiT、Flow Matching | 10–12k |
| 4 | 结构化稀疏 latent：TRELLIS 与 TRELLIS.2 | SLAT、两阶段生成、多种解码器；O-Voxel、SC-VAE、三阶段、PBR、级联到 1536³；简单对比 Direct3D-S2 / SparseFlex / SAM 3D / Direct3D-V3 / Pixal3D | 3DGS、Flow Matching、DiT | 12–15k（重点篇） |
| 5 | 纹理与 PBR | TEXTure → SyncMVD → Paint3D/TEXGen → Hunyuan-Paint/MV-Adapter/RomanTex/MaterialMVP → TRELLIS.2 第三阶段、Lafite、SUPRA-Tex | ControlNet、IP-Adapter（reference-net 和它的思路相近） | 10k |
| 6 | 艺术家风格的 mesh 和"可用资产" | PolyGen → MeshGPT → MeshAnything V2 → BPT → Meshtron → DeepMesh → PolyGen；部件生成；UV；自动绑定（只综述） | VQ-VAE（MeshGPT 用了残差向量量化）、蒙皮 | 8–10k |
| 附录 | 数据与评测 | Objaverse 清洗、指标 | — | 4k |

**每篇可做的实验**（CPU 部分每个都应在几秒内跑完）

1. **第 1 篇**
   - CPU：2D 的 SDS 玩具。把一个解析的高斯混合当作"扩散先验"（score 可以直接算），用 SDS 去优化一组可微参数，复现 mode-seeking 和过饱和现象；再实现一个 particle 版的 VSD 做对比。
   - GPU：用 Zero123++ 生成多视角图，再用 InstantMesh 重建，展示多视角不一致造成的几何缺陷。
2. **第 2 篇**
   - CPU，全部几秒内完成：
     - 对解析 SDF（立方体、圆环）分别做 Marching Cubes 和 Dual Contouring（用 QEF 求顶点），对比尖锐边保留得怎样。
     - 演示"UDF 减偏移再做 MC"产生的双层表面。
     - 写一个最小的 O-Voxel 风格例子：把 mesh 转成体素边交点和 QEF 顶点，再转回 mesh。
3. **第 3 篇**
   - CPU：2D 版的 vecset 解码器。查询点对 M 个 latent 做 cross-attention，可视化注意力权重，说明它就是去掉显式坐标后的 RBF 插值。可以只做前向演示，加上几秒钟的过拟合训练。
   - GPU：用 Hunyuan3D 2.1 或 TripoSG 推理，改变 token 数（512 / 2048 / 4096）观察细节怎么变；也可以在 ShapeNet 子集上训一个迷你的 3DShape2VecSet。
4. **第 4 篇**
   - CPU：用 numpy 演示稀疏残差自编码里的 space-to-channel 打包和组平均（8C → 2C），以及 1024³ 下 16 倍下采样后的 token 数估算。
   - GPU（需 ≥24GB）：用 TRELLIS.2 跑 512³ / 1024³ / 级联 1536³，对比耗时和细节；用同一张图跑 TRELLIS 1，对比 3DGS 烘焙得到的贴图和原生 PBR。
5. **第 5 篇**
   - CPU：在一个低面数球面上，用 numpy 做"多视角反投影到 UV，按入射角加权"，可视化空洞和接缝；再用 1D 或 2D 的例子演示 SyncMVD 那种"每一步在 UV 空间平均"的效果。
   - GPU：给同一个白模分别用 Hunyuan3D-Paint 2.1 和 TRELLIS.2 的贴图模式上色，在不同 HDRI 下重新打光，比较 albedo 里残留了多少光照。
6. **第 6 篇**
   - CPU：拿一个小 OBJ，实现三种 tokenization：朴素的每面 9 个 token、MeshAnything V2 的 AMT、简化版 BPT 的 block 加 offset。统计压缩率，和论文里的约 50% / 75% 对比。
   - GPU：对 TRELLIS.2 生成的 mesh 依次跑 DeepMesh 或 MeshAnything V2 重拓扑、PartUV 展开、UniRig 或 Puppeteer 绑定，记录每一步在哪里失败。这部分和你的 avatar 方向最相关。

---

# 4. 没核实清楚、写作时要再确认的地方

1. **Hunyuan3D 2.1 的参数量来源互相矛盾**：2.1 仓库写 Shape 3.3B、Paint 2B，2.0 仓库里列的 2.1 是 3.0B 和 1.3B。2.5 报告说 LATTICE 最大 10B，LATTICE 论文写 0.6B–4.5B。2.1 论文写形状数据 10 万+，规模明显偏小，可能只是教程性质的描述。
2. **协议没看到原文**：TripoSG、Direct3D-S2、SAM 3D Objects 的协议没有直接看到；Seed3D 是否有权重也没确认（目前只看到火山引擎服务）。CLAY 是否完全没有开源权重，以及它的会议出处（应为 SIGGRAPH 2024 / TOG），都要再核对。
3. **部分会议出处只来自搜索摘要**：SyncDreamer、Wonder3D（ICLR / CVPR 2024）、Direct3D-S2、RigAnything / UniRig（SIGGRAPH 2025）。RomanTex、MaterialMVP、DeepMesh 的 arXiv 编号我没有核实，只核实了 CVF 页面。
4. **TRELLIS 细节**：辐射场解码器的具体参数（局部网格大小、秩）、GLB 导出时 3DGS 怎么烘焙到贴图，都只来自配置文件名和 TRELLIS.2 论文里的描述，没有读代码。
5. **TRELLIS.2 细节**：几何 latent 的通道数 32 是我从论文表格（306K ÷ 9.6K）和配置名 `f16c32` 推出来的，论文正文没有直接写。分裂权重的具体参数化方式在补充材料里，我没有读。
6. **2026 年工作只读了摘要和 README**：Filigree3D、Hi3D 3.0、Direct3D-V3、Pixal3D、TaoTex、SUPRA-Tex、UltraTex、Lafite，没有核对正文数字。TriFlow（标注 ECCV'26）只有作者推文和视频页面，Hunyuan3D-PolyGen 没有论文。
7. **Meshtron 是否开源**没查到。Hunyuan3D 3.0 的"1536³ / 36 亿体素"只来自官方推文的转载。
8. 这个领域每个月都有新的 SOTA 声明，正式写作时建议再搜一遍 2026 年 11–12 月的新工作，特别是 TRELLIS.2 的后续工作和腾讯、字节的开源动态。
