# pixelcnn：PixelCNN 实验

对应博客文章 [生成模型概览：分类、自回归模型与 AutoEncoder](https://chaowang15.github.io/deep-learning/generative-models/) 第 4 节。数据和 `code/vae/` 共用（`code/data/FashionMNIST/raw`）。

| 文件 | 内容 |
|---|---|
| `pixelcnn.py` | masked convolution（mask A / B）、训练用的 NLL、逐像素采样 |
| `check_mask.py` | 检查因果性：位置 (14, 14) 的输出只依赖它之前的像素 |
| `pixelcnn_exp.py` | 在二值化 FashionMNIST 上训练小 PixelCNN，和“像素独立”基线比较 NLL，并采样（4 核 CPU 约 12 分钟） |

```bash
cd code/pixelcnn
python check_mask.py
python pixelcnn_exp.py    # -> assets/generative-models/
```
