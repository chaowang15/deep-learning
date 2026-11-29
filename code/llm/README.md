# llm/：大语言模型

对应博客文章 [大语言模型基础](https://chaowang15.github.io/deep-learning/llm-basics/)。

数据：Tiny Shakespeare（约 1.1 MB），下载到 `/tmp/data/shakespeare.txt`（或用环境变量 `DATA` 指定路径）：

```bash
curl -o /tmp/data/shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
pip install regex          # GPT-2 的预切分正则需要 \p{L}
```

| 文件 | 内容 |
|---|---|
| `bpe.py` | 字节级 BPE（GPT-2 风格的正则预切分）：训练、编码、解码 |
| `basics_exp.py` | 实验：BPE 词表大小与序列长度；n-gram 语言模型（n = 1..6）的训练和验证损失；n-gram 采样。CPU 约 1 分钟 |
| `basics_figs.py` | 画图，输出到 `assets/llm-basics/` |
