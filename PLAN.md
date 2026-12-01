# 计划和待办

不发布到网站（`_config.yml` 里 exclude）。写作规范见 [README](README.md#写作规范)。

## 待办

- [ ] 三维视觉系列：NeRF、3D Gaussian Splatting、Triplane（`series.yml` 的分类描述和 3d-basics 已经预告）。NeRF 的代码草稿在远程分支 `claude/project-thread-s9vyfg` 的 `code/nerf/`。
- [x] 三维动画基础（骨骼、蒙皮、IK、retargeting）：`3d-animation/`、`code/anim/`，已完成。可以补的：3d-basics 第 3.4 节提到 SMPL 处加一个指向 3d-animation 第 7.3 节的链接；以后写神经网络 avatar 时把第 12.3 节展开。
- [ ] “快速生成”分类目前只有一致性模型一篇；DMD 等蒸馏方法在“视频与数字人”的 fast-video-diffusion 里。考虑补一篇蒸馏方法，或调整分类。
- [ ] 考虑把 gpt2-from-scratch 第 12 节“手写反向传播”（约 440 行）拆成独立的一篇。

## 需要重画或替换的图

文字已经按正确的内容改过，图注里也说明了问题，图本身还没动。

画错的：

- [ ] `assets/diffusion-study/reverse-process-steps.png`：图中写“第一步只减一小部分，后面越减越多”“because beta increases”。实际采样时 β 递减，系数在采样初期更大（t = 1000 时 0.020，t = 10 时 0.006）；√(1 − ᾱ) 缺下标 t。
- [ ] `assets/diffusion-study/forward-process-steps.png`：从 t = 0 数到 t = 10，正文是 x₀ 为原图、T = 1000。
- [ ] `assets/diffusion-study/beta-schedule-linear-vs-scaled.png`：图例写 “Non-linear Beta”，正文叫 scaled linear。可以按文中两段代码直接重画。
- [ ] `assets/transformer-study/rnn-single-layer.png`、`rnn-two-layer.png`：上一时刻隐状态的权重标成了 b_i，应为 u_i；缺偏置和 tanh。
- [ ] `assets/transformer-study/qk-scores-phi.png`：Q 和 K 的形状画反了（Q 应为 4×3，乘 3×4 的 Kᵀ）。
- [ ] `assets/generative-models/vae-full-picture.png`：“Probilistic Decoder” 拼写错误。

建议重画成本站风格的（内容没错，是课件截图或第三方图）：

- [ ] transformer-study：一张可以高亮当前模块的 Transformer 结构 SVG，替代已删除的原论文图 1 局部裁剪。
- [ ] VAE / GAN：`cs231n-vae-forward.png`、`cs231n-vae-reparameterization.png`、`cs231n-vae-decoder-generative-process.png`、`cs231n-gan-two-player-game.png`（英文文字多的课件截图）。

来源待确认：

- [ ] `assets/diffusion-study/sunflower-example.png`、`beta-schedule-linear-vs-scaled.png`、`assets/transformer-study/padding-mask.png`：没有找到原始出处，图注里写了“来源未确认”。
- [ ] `assets/generative-models/vae-full-picture.png` 图注写的是 Lilian Weng 的博客，待核对。

## 待确认

- [ ] metrics 篇实验表里 KID 一列按“原始值，未乘 10³”标注（代码里没有乘 10³），需要重跑确认。
- [ ] gpt2-from-scratch 第 13 节“logits 相关约 8 GB”的拆分（bf16 logits + fp32 副本 + fp32 梯度）是按总数反推的，没有实测。
- [ ] 本机没有 PyTorch，这次修改中新增或改动的 PyTorch 代码块没有运行过；NumPy 和纯 Python 的例子运行过。下次在有 torch 的环境里把各篇的“代码检查”小节跑一遍。

