# ldm/：Latent Diffusion 实验

对应文章 [Latent Diffusion](https://chaowang15.github.io/deep-learning/latent-diffusion/) 第 3–7 节：FashionMNIST 上的两阶段 Tiny LDM，加一个像素空间的对照组。

代码只有一个文件 `ldm.py`。自编码器（`TinyAutoencoderKL`）、缩放因子、训练一步、DDIM + CFG 采样都和页面上的代码一致，U-Net 和调度表复用 `code/diffusion/src/`。

## 运行

```bash
cd code/ldm
# 数据：code/data/FashionMNIST（下载方法见 code/adapters/README.md）
python ldm.py ae 4       # 第一阶段：f=4 自编码器，2000 步（约 13 分钟）
python ldm.py latent     # 第二阶段：latent 空间扩散，3000 步（约 2 分钟）
python ldm.py pixel      # 对照组：同一个 U-Net 在像素空间训练 3000 步（约 21 分钟）
python ldm.py ae 2       # 可选：第 4 节的 f 对比（各约 13 分钟）
python ldm.py ae 8
python ldm.py figs       # recon_by_f / latent_channels / samples_{pixel,latent} / decode_noise_vs_sample
```

每一步都可以在末尾加步数，例如 `python ldm.py pixel 1000`。结果都写到 `outputs/`，不进 git。`THREADS` 环境变量设置 CPU 线程数，默认 4。

**时间都花在哪：** latent 扩散本身只要 2 分钟左右。慢的是自编码器（在 32×32 全分辨率上做卷积，每步约 0.4 秒）和像素对照组（每步约 0.4 秒，比 latent 版慢约 13 倍，这正是文章要展示的点）。只想看 LDM 本身的话，跑前两步就够了。

## 设置

| | 第一阶段：自编码器 | 第二阶段：扩散 |
|---|---|---|
| 模型 | `TinyAutoencoderKL(ch=64, z_ch=4)`，f = 2 / 4 / 8 | `ClassConditionedTinyUNet(base_channels=64)`，约 78 万参数 |
| 损失 | L1 + 1e-6·KL | ‖ε − ε_θ(z_t, t, y)‖²，T = 300 |
| 优化 | Adam 2e-4，batch 64，2000 步 | AdamW 2e-4，batch 64，3000 步，10% 丢标签 |
| 数据 | FashionMNIST 补边到 32×32，[-1, 1] | latent 事先缓存 (μ, log σ²)，每步重新采样 z |
| 评估 | 2000 张测试图的 PSNR | 每类 8 张，DDIM 50 步，CFG w = 3，固定初始噪声 |

## 和文章里的数字对照

文章的数字来自 2026-11-27 那次运行（当时的脚本没有保留）。这份代码是 2026-11-29 按文章代码和当时的日志重建的，并完整重跑了一遍（单个种子，4 核 CPU）：

| 指标 | 文章 | 重跑 |
|---|---|---|
| 自编码器测试 PSNR：f=2 / 4 / 8 | 37.6 / 26.0 / 22.1 dB | 39.1 / 27.5 / 23.2 dB |
| f=4 latent 标准差 → 缩放因子 s | 0.70 → 1.43 | 0.70 → 1.43 |
| 训练每步：像素 / latent | 0.42 / 0.031 秒 | 0.48 / 0.037 秒（同样快约 13 倍） |
| 3000 步训练：像素 / latent | 约 21 / 1.6 分钟 | 24.2 / 1.9 分钟 |
| 生成 80 张：像素 / latent + 解码 | 13.0 / 1.1 + 0.16 秒 | 15.6 / 1.6 + 0.15 秒 |
| 最终 loss：像素 / latent | 约 0.07 / 0.19 | 0.070 / 0.191 |

结论和文章一致：训练 3000 步后，latent 版的衣服、裤子、鞋已经清晰可辨，只是偏平滑；像素版还是一片条纹和噪点。直接解码 N(0, I) 只能得到没有意义的纹理。

在这台机器上，每个自编码器约 13 分钟，像素对照组约 24 分钟，latent 扩散不到 2 分钟。全部跑完约 66 分钟，只跑主线（`ae 4` 和 `latent`）约 16 分钟。
