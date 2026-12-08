# code/：学习代码

博客文章对应的学习代码。Jekyll 构建时排除整个 `code/` 目录，它不会出现在网站上，只在 GitHub 上可见。

| 目录 | 内容 |
|---|---|
| [`foundations/`](foundations/) | 数学基础、神经网络基础两篇的数值验证和小实验 |
| [`diffusion/`](diffusion/) | DDPM 从零实现，一个阶段一个 notebook |
| [`pixelcnn/`](pixelcnn/) | 生成模型概览：PixelCNN（masked convolution）实验 |
| [`vae/`](vae/) | VAE / VQ-VAE 实验 |
| [`gan/`](gan/) | GAN / DCGAN / WGAN-GP / VQGAN 实验 |
| [`flow/`](flow/) | Flow Matching / Rectified Flow 实验 |
| [`score/`](score/) | Score SDE 实验（Langevin、VP/VE、反向 SDE、概率流 ODE、似然） |
| [`metrics/`](metrics/) | 生成模型评测指标：IS、FID、KID、精确率与召回率 |
| [`consistency/`](consistency/) | 一致性模型实验（二维 CD / CT，FashionMNIST 一致性蒸馏） |
| [`dit/`](dit/) | DiT 实现与实验 |
| [`vitclip/`](vitclip/) | ViT 与 CLIP 实现与实验，MAE / DINO 的小检查 |
| [`sd/`](sd/) | Stable Diffusion 常用推理操作（负向提示、图生图、局部重绘、Textual Inversion）的 CPU 检查 |
| [`adapters/`](adapters/) | ControlNet、T2I-Adapter、LoRA、IP-Adapter 实验（FashionMNIST 上冻结的 Tiny U-Net） |
| [`ldm/`](ldm/) | Latent Diffusion：KL 自编码器 + latent 扩散 + 像素对照 |
| [`llm/`](llm/) | LLM：BPE 分词器、n-gram 语言模型、GPT-2 从零实现与训练 |
| [`posttrain/`](posttrain/) | 后训练：SFT、DPO、RFT、GRPO（玩具任务上的小 Llama） |
| [`moe/`](moe/) | 混合专家 MoE：路由、负载均衡、细粒度和共享专家，放进小 Llama |
| [`mllm/`](mllm/) | 多模态 LLM：迷你 CLIP + 小 Llama 的迷你 LLaVA，两阶段训练和投影层、token 数量的对比 |
| [`geom3d/`](geom3d/) | 三维基础：旋转的各种表示和互相转换、针孔相机与射线、旋转表示回归实验 |
| [`anim/`](anim/) | 三维动画基础：骨骼和正向运动学、LBS / DQS 蒙皮、权重拟合、IK、retargeting、BVH（NumPy） |
| [`nerf/`](nerf/) | NeRF：合成场景、位置编码、体渲染、分层和逆 CDF 采样、四组对照实验 |
| [`gs/`](gs/) | 3D Gaussian Splatting：纯 PyTorch 的可微光栅化器、自适应密度控制、四组对照实验（可选 gsplat 后端） |
| [`grids/`](grids/) | 体素、多分辨率哈希编码、Triplane、TensoRF 的 VM 分解（纯 PyTorch），接到 NeRF 的体渲染上的对比实验和二维拟合实验 |
| [`3dgen/`](3dgen/) | 三维生成：二维玩具上的 SDS 和粒子版 VSD（NumPy），Zero123++ + InstantMesh 的多视角不一致实验（GPU） |
| [`systems/`](systems/) | 大规模训练与高效推理的示例代码 |
| [`avatar/`](avatar/) | 视频与数字人：视频生成基础与人脸模型、视频 DiT 底座、流式数字人、少步蒸馏、音频对齐与 STFT / mel、定制管线和端到端延迟的 CPU 小实验 |
| [`tools/`](tools/) | 站点维护脚本：章节链接、术语表、术语首次出现检查 |
| [`_template/`](_template/) | 新论文 / 新主题学习项目的骨架，复制后改名即可 |

## 文章 → 代码

每篇文章的完整可运行代码在哪、怎么跑。耗时都是 4 核 CPU 上的大概时间。只有页面代码片段、没有完整实验的文章也列出来，方便查。

| 文章 | 代码 | 入口 | 耗时 |
|---|---|---|---|
| 数学基础、神经网络基础 | [`foundations/`](foundations/) | `math_checks.py`、`nn_checks.py`、`nn_numpy.py`（NumPy 与 PyTorch 对照） | 几秒 |
| DDPM 从零实现 | [`diffusion/`](diffusion/) | `src/`、`notebooks/00–05`、`pytest` | 训练约 25 分钟 |
| DDIM | [`diffusion/`](diffusion/) | `src/sample.py`（`sample_ddim`、`ddim_invert`）、`tests/test_sample.py` | 几秒（画图脚本未保留） |
| 生成模型概览 | [`pixelcnn/`](pixelcnn/) | `fvbn_2x2.py`（第 4.1 节的 2×2 小例子）、`fvbn_2x2_variants.py rnn / cnn`（第 4.2、4.3 节）、`ae_2x2.py`（第 5.4 节）、`check_mask.py`、`pixelcnn_exp.py`（数据同 `vae/`） | 小例子几秒到十几秒；实验约 12 分钟 |
| VAE / VQ-VAE | [`vae/`](vae/) | `vae_exp.py`、`vae_sigma.py`、`vqvae_exp.py` | 约 22 分钟 |
| GAN | [`gan/`](gan/) | `toy_exp.py`、`mnist_gan.py`、`vqgan.py` | 约 12 分钟 |
| Flow Matching | [`flow/`](flow/) | `toy_exp.py`、`fmnist_fm.py` | 约 20 分钟 |
| Score SDE | [`score/`](score/) | `toy_exp.py`、`fmnist_sde.py` | 约 30 分钟 |
| 生成模型的评测 | [`metrics/`](metrics/) | `metrics_exp.py`（`metrics_exp.py figs` 只重画图） | 约 1 分钟 |
| 一致性模型 | [`consistency/`](consistency/) | `toy_cm.py`、`cd_fmnist.py` | 约 22 分钟 |
| DiT | [`dit/`](dit/) | `train_dit.py` 等，见目录 README | 主实验约 23 分钟 |
| ViT 与 CLIP | [`vitclip/`](vitclip/) | `exp_data_size.py`、`exp_clip.py`；自监督一节 `ssl_checks.py` | 约 14 分钟（检查几秒） |
| ControlNet | [`adapters/`](adapters/) | `train_base.py` → `controlnet.py` | 底模约 25 分钟 + 12 分钟 |
| T2I-Adapter | [`adapters/`](adapters/) | `train_base.py` → `t2i_adapter.py` | 约 10 分钟（共用底模） |
| LoRA | [`adapters/`](adapters/) | `train_base.py` → `lora.py` | 约 15 分钟（共用底模） |
| IP-Adapter | [`adapters/`](adapters/) | `ip_adapter.py --device cuda`（自己训练底模） | A100 约 9 分钟 |
| 大规模训练、高效推理 | [`systems/`](systems/) | 见目录 README | 几秒到几分钟 |
| 三维基础 | [`geom3d/`](geom3d/) | `geom3d_checks.py`、`rot_regress.py`、`figs.py` | 检查几秒；实验每种表示约 40 秒 |
| 三维动画基础 | [`anim/`](anim/) | `anim_checks.py`、`skin_exp.py`、`fit_weights.py`、`ik_exp.py`、`retarget.py`、`curves.py` | 每个几秒以内 |
| NeRF | [`nerf/`](nerf/) | `nerf_checks.py`；`scene.py` → `nerf.py all --preset gpu --device cuda` → `pe_fit.py` → `figs.py` | 检查几秒；实验需要 GPU，每个设置估计 20–60 分钟（未实测，见 `PLAN.md`） |
| 3D Gaussian Splatting | [`gs/`](gs/) | `gs_checks.py`、`figs.py schematic`；`train_gs.py all --backend gsplat --device cuda` → `train_gs.py compare` → `figs.py results` | 检查约 1 秒；实验需要 GPU，每个设置估计 3–10 分钟（gsplat，未实测，见 `PLAN.md`） |
| 显式与混合表示（体素、哈希网格、Triplane） | [`grids/`](grids/) | `grids_checks.py`；`../nerf/scene.py` → `train.py all --device cuda` → `fit2d.py` → `figs.py` | 检查约 1 秒；实验需要 GPU，每个设置估计 10–30 分钟（未实测，见 `PLAN.md`） |
| 三维生成全景 | [`3dgen/`](3dgen/) | `toy2d.py check`、`toy2d.py run` → `figs.py`；GPU 实验 `mv_inconsistency.py gen` → `recon` → `summary`（在 InstantMesh 仓库里运行） | 玩具实验约 10 秒；GPU 实验估计 15–30 分钟（未实测，见 `PLAN.md`） |
| LLM 基础 | [`llm/`](llm/) | `basics_exp.py` | 约 1 分钟 |
| GPT-2 从零实现 | [`llm/`](llm/) | `gpt2.py`、`train_shakespeare.py`、`verify_pretrained.py`；数据和完整训练脚本 `prepare_data.py` → `train_gpt2.py`、`train_checks.py`；手写反向传播 `gpt2_numpy.py check`、`gpt2_numpy.py train`（约 2 分钟） | 约 18 分钟（`train_gpt2.py --preset tiny` 约 20 分钟） |
| 从 GPT-2 到 Llama | [`llm/`](llm/) | `llama.py`、`llama_checks.py`、`llama_exp.py ladder / extrap / kvcache` | 约 40 分钟 |
| 后训练实战：SFT 和 DPO | [`posttrain/`](posttrain/) | `pretrain.py` → `exp.py sft` → `exp.py noisy`（`exp.py dpo` 是第 8.1 节的对照，`exp.py figs` 画图） | 预训练约 18 分钟，每个实验 15–25 分钟 |
| 推理模型的强化学习：GRPO | [`posttrain/`](posttrain/) | `exp_grpo.py main`（需要 `exp.py noisy` 的 `sft_noisy.pt`）、`exp_grpo.py reason`、`exp_grpo.py figs` | 约 50 分钟 |
| 混合专家模型 MoE | [`moe/`](moe/) | `moe_checks.py`；`moe_exp.py run <name>`（7 个设置）→ `moe_exp.py figs` | 检查几秒；每个设置 6–10 分钟，共约 50 分钟 |
| 多模态 LLM：LLaVA | [`mllm/`](mllm/) | `exp.py clip` → `exp.py llm` → `exp.py runs`（7 个设置）→ `figs.py` | CLIP 约 3 分钟，LLM 约 5 分钟，每个设置约 2.5 分钟，共约 25 分钟 |
| Latent Diffusion | [`ldm/`](ldm/) | `ldm.py ae 4` → `ldm.py latent`（`pixel`、`ae 2/8` 可选） | 主线约 16 分钟，全部约 66 分钟 |
| Stable Diffusion | [`sd/`](sd/) | `sd_ops_checks.py`（第 10 节的推理操作） | 几秒 |
| 视频与数字人（Muse 解析除外） | [`avatar/`](avatar/) | 每篇一个脚本，见目录 README | 每个几秒到几十秒 |
| Transformer、Muse | 无 | 只有页面上的代码片段，没有完整实验 | |

约定：

- 数据放 `code/data/`，生成结果放各项目的 `outputs/`，都不进 git。
- 这里只跑小样本例子；真正的大规模训练另开仓库。
- 文章里的实验脚本一律提交到这里，不要只留在临时目录。新文章写完后在上面的表里加一行。
- 开新主题：`cp -r code/_template code/<topic>`，然后按 `_template/README.md` 填。
