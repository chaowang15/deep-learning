# adapters/：ControlNet、T2I-Adapter、LoRA、IP-Adapter 实验

四篇文章的完整实验代码，都在 FashionMNIST 的冻结小扩散模型上做：

- [ControlNet：给扩散模型加上结构控制](https://chaowang15.github.io/deep-learning/controlnet/)（第 4、5 节）
- [T2I-Adapter](https://chaowang15.github.io/deep-learning/t2i-adapter/)（第 6 节）
- [LoRA](https://chaowang15.github.io/deep-learning/lora/)（第 4、5 节）
- [IP-Adapter：让扩散模型用图片当提示词](https://chaowang15.github.io/deep-learning/ip-adapter/)（第 8 节）

底模是 [DDPM 篇](https://chaowang15.github.io/deep-learning/ddpm-from-scratch/)第 9 节的类别条件 Tiny U-Net（FashionMNIST，$T=300$，基础通道 48，461,633 个参数），网络和调度表直接复用 `code/diffusion/src/`。模型代码和页面上的代码块一致，这里补上了页面没有展开的部分：数据、训练循环、评估、画图。

## 运行

```bash
cd code/adapters
pip install torch torchvision opencv-python-headless matplotlib
# 数据下载到 code/data/（只需一次）
python -c "import torchvision as tv; [tv.datasets.FashionMNIST('../data', train=s, download=True) for s in (True, False)]"

python train_base.py                            # 1. 底模，4000 步（CPU 约 25–30 分钟）
python controlnet.py                            # 2. ControlNet，零初始化，3000 步（约 12 分钟）
python controlnet.py --init random --steps 1500 #    对照：输出零卷积换成随机初始化（约 6 分钟）
python controlnet.py --figs
python t2i_adapter.py                           # 3. T2I-Adapter，2000 步（约 10 分钟）
python t2i_adapter.py --figs                    #    F1 曲线和 ControlNet 画在一起
python lora.py                                  # 4. 全量微调 + LoRA r=1/4/16，各 1000 步（共约 15 分钟）
python lora.py --figs
python ip_adapter.py --device cuda              # 5. IP-Adapter：自己的底模 + 拼接 vs 解耦，各 20000 步（A100 约 9 分钟）
python ip_adapter.py --attn-share               #    拼接模型里图像 token 分到的注意力
python ip_adapter.py --figs
```

前三个实验的结果（checkpoint、JSON、图）写到 `outputs/`，不进 git，也不会覆盖博客 `assets/` 里的图。`ip_adapter.py` 的 checkpoint 也在 `outputs/`，JSON 和图直接写到 `assets/ip-adapter/`；它不用 `train_base.py` 的底模（那个底模的类别不经过 cross-attention），而是自己训练一个类别只走 cross-attention 的底模。它需要 GPU 才能在几分钟内跑完，全程关掉 TF32（原因见文章第 8.2 节）。环境变量 `THREADS` 设置 CPU 线程数（默认 4），`BASE_CKPT` 可以换一个底模。

## 文件

| 文件 | 对应 | 内容 |
|---|---|---|
| `shared.py` | 三篇共用 | 数据读取、Canny 条件图、η=0 的 DDIM、边缘 F1、固定的评估集、拼图 |
| `train_base.py` | DDPM 篇第 6、9 节 | 训练底模：batch 128，AdamW 1e-3，10% 丢类别 |
| `controlnet.py` | ControlNet 篇第 4、5 节 | 零卷积、`TinyControlBranch`、`TinyControlNet`、自检、训练、control scale 扫描 |
| `t2i_adapter.py` | T2I-Adapter 篇第 6 节 | `TinyT2IAdapter`、接进 U-Net 的前向、训练、ω 扫描、推理测速 |
| `lora.py` | LoRA 篇第 4、5 节 | `LoRALinear`、`LoRAConv2d`、注入 / 保存 / 合并、全量微调对比、强度扫描 |
| `ip_adapter.py` | IP-Adapter 篇第 5、8 节 | 类别只走 cross-attention 的 Tiny U-Net、`ImageProjModel`、`IPCrossAttention`（和第 5.1 节同一份代码）、充当 CLIP 的冻结 CNN 和独立的打分 CNN、拼接 vs 解耦训练、λ = 0 检查、λ 扫描、检索、注意力占比 |

## 实验设置

| | ControlNet | T2I-Adapter | LoRA |
|---|---|---|---|
| 训练什么 | 控制分支（复制的前半段 + 零卷积） | 只看条件图的小 adapter | 所有 Conv2d / Linear 上的 B、A |
| 可训练参数 | 328,433 | 236,160 | r=1/4/16：6,427 / 25,708 / 102,832 |
| 数据 | 训练图 + 它的 Canny(50,150) 边缘图 | 同左 | 训练图的 Canny 线稿作为新的生成目标 |
| 优化 | batch 64，AdamW 1e-4，3000 步 | batch 64，AdamW 1e-4，2000 步 | batch 64，LoRA 1e-3 / 全量 1e-4，1000 步 |
| 丢类别 | 50% | 50% | 10% |
| 评估 | 测试集前 64 张的边缘图，不给类别，DDIM 20 步，固定 $x_T$，边缘 F1（1 像素容差） | 同左 | 512 张测试线稿，固定 $t$ 和噪声的去噪损失 |

## 和文章里的数字对照

文章的数字来自 2026-11-27 的一次运行（当时的脚本没有保留）。这里的代码是 2026-11-29 按文章代码和当时的日志重建的，底模也重新训练了一次，所以具体数字会和文章有小幅差别，趋势应该一致。

2026-11-29 重跑结果（单个种子，4 核 CPU）：

| 指标 | 文章 | 重跑 |
|---|---|---|
| 底模 loss（4000 步） | 约 0.077 | 0.078（35 分钟，和其他任务并行） |
| ControlNet 第 0 步 F1 / 不受控基线 | 0.62 / 0.64 | 0.61 / 0.64 |
| ControlNet 开始起飞 | 约 300 步 | 约 500 步 |
| ControlNet 1000 / 3000 步 F1 | — / 0.867 | 0.830 / 0.833（约 13 分钟） |
| 随机初始化 ControlNet 起飞 / 1500 步 F1 | 约 750 步 / 0.83 | 约 600 步 / 0.81 |
| control scale 0 / 0.5 / 1 / 1.5 / 2 的 F1（8 张） | 0.68 / 0.78 / 0.88 / 0.94 / 0.97 | 0.67 / 0.76 / 0.85 / 0.89 / 0.95 |
| T2I-Adapter 第 0 步 / 2000 步 F1 | 0.707 / 0.820 | 0.704 / 0.795（约 8 分钟） |
| ControlNet 2000 步 F1（同设置对比） | 0.849 | 0.839 |
| T2I ω = 0 / 1 / 2 的 F1 | 0.62 / 0.82 / 0.94 | 0.61 / 0.80 / 0.88 |
| 推理耗时：base / adapter 算一次 / 每步重算 | 1.21 / 1.45 / 2.38 s | 1.12 / 1.08 / 1.56 s |
| LoRA：底模在线稿上的损失 | 0.224 | 0.219 |
| 全量 / r=1 / r=4 / r=16 验证损失（1000 步） | 0.0764 / 0.0951 / 0.0802 / 0.0760 | 0.0727 / 0.0899 / 0.0790 / 0.0713（每组约 4 分钟） |
| r=4：s=0 等于底模 / 合并后最大差 | 是 / 3.7e-5 | 是 / 5.2e-5 |

结论和文章一致：零初始化的 ControlNet 前几百步输出不变，然后突然收敛；随机初始化起步更晚；T2I-Adapter 第 0 步就扰动了输出，起步快、最终 F1 低于 ControlNet；LoRA r=4 用 5.6% 的参数接近全量微调，r=16 基本持平。重跑时 ControlNet 起飞晚了约 200 步，T2I-Adapter 的最终 F1 低了约 0.025；测速时"adapter 算一次"和 base 几乎一样快，"每步重算"明显更慢，这几处都在单种子小实验的正常波动范围内。

## 易错点

1. **ControlNet 要先复制、再冻结。** `TinyControlNet` 内部先 `deepcopy` 再冻结 base，所以传进去的 base 必须是没冻结的（`load_base(frozen=False)`）。传一个已冻结的 base，复制出来的 encoder 也是冻结的，不会报错，但能训练的只剩条件编码器和零卷积。`self_check` 会检查这一点。
2. **冻结不等于 `no_grad`。** ControlNet 的残差、adapter 的特征都要穿过冻结的 decoder 才影响 loss，冻结模型的前向不能包在 `torch.no_grad()` 里。
3. **F1 看相对值。** 不受控的生成图和不匹配的边缘图比，F1 也有约 0.64，要看比这个基线高多少。
4. **T2I-Adapter 的特征在采样循环外算一次。** 它不依赖 $x_t$ 和 $t$；每步重算是常见的错误写法，测速时能看到差别。
5. **LoRA 的学习率单独设。** LoRA 用 1e-3、全量微调用 1e-4；训练时强度 $s$ 一直是 1，推理时再调。
