# code/：学习代码

博客文章对应的学习代码。Jekyll 构建时排除整个 `code/` 目录，它不会出现在网站上，只在 GitHub 上可见。

| 目录 | 内容 |
|---|---|
| [`foundations/`](foundations/) | 数学基础、神经网络基础两篇的数值验证和小实验 |
| [`diffusion/`](diffusion/) | DDPM 从零实现，一个阶段一个 notebook |
| [`vae/`](vae/) | VAE / VQ-VAE 实验 |
| [`gan/`](gan/) | GAN / DCGAN / WGAN-GP / VQGAN 实验 |
| [`flow/`](flow/) | Flow Matching / Rectified Flow 实验 |
| [`score/`](score/) | Score SDE 实验（Langevin、VP/VE、反向 SDE、概率流 ODE、似然） |
| [`consistency/`](consistency/) | 一致性模型实验（二维 CD / CT，FashionMNIST 一致性蒸馏） |
| [`dit/`](dit/) | DiT 实现与实验 |
| [`vitclip/`](vitclip/) | ViT 与 CLIP 实现与实验 |
| [`llm/`](llm/) | 大语言模型：BPE 分词器、n-gram 语言模型、GPT-2 从零实现与训练 |
| [`systems/`](systems/) | 大规模训练与高效推理的示例代码 |
| [`_template/`](_template/) | 新论文 / 新主题学习项目的骨架，复制后改名即可 |

约定：

- 数据放 `code/data/`，生成结果放各项目的 `outputs/`，都不进 git。
- 这里只跑小样本例子；真正的大规模训练另开仓库。
- 开新主题：`cp -r code/_template code/<topic>`，然后按 `_template/README.md` 填。
