# pixelcnn：PixelCNN 实验

对应博客文章 [生成模型概览：分类、自回归模型与 AutoEncoder](https://chaowang15.github.io/deep-learning/generative-models/) 第 4 节和第 5.4 节。数据和 `code/vae/` 共用（`code/data/FashionMNIST/raw`）。

| 文件 | 内容 |
|---|---|
| `fvbn_2x2.py` | 第 4.1 节的完整小例子：2×2 彩色纯色图，12 个 256 类 softmax 的自回归 MLP，数据处理、loss、训练、算概率、采样（CPU 约 3 秒） |
| `fvbn_2x2_variants.py` | 第 4.2 / 4.3 节：同一个例子把网络换成 GRU（`rnn`）或一维 masked convolution（`cnn`），其余不变；带因果性检查（几秒到十几秒） |
| `ae_2x2.py` | 第 5.4 节：同一个 2×2 例子上训练 12 → 2 → 12 的 AutoEncoder，重建完美但 latent 只占 4 个点，随机取 z 多半解码不出纯色图（CPU 约 2 秒） |
| `pixelcnn.py` | masked convolution（mask A / B）、训练用的 NLL、逐像素采样 |
| `check_mask.py` | 检查因果性：位置 (14, 14) 的输出只依赖它之前的像素 |
| `pixelcnn_exp.py` | 在二值化 FashionMNIST 上训练小 PixelCNN，和“像素独立”基线比较 NLL，并采样（4 核 CPU 约 12 分钟） |

```bash
cd code/pixelcnn
python fvbn_2x2.py
python fvbn_2x2_variants.py rnn
python fvbn_2x2_variants.py cnn
python ae_2x2.py
python check_mask.py
python pixelcnn_exp.py    # -> assets/generative-models/
```
