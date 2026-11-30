# llm/：LLM

对应博客文章 [从 GPT-2 到 Llama](https://chaowang15.github.io/deep-learning/gpt2-to-llama/)、[LLM 基础](https://chaowang15.github.io/deep-learning/llm-basics/) 和 [GPT-2 从零实现](https://chaowang15.github.io/deep-learning/gpt2-from-scratch/)。

数据：Tiny Shakespeare（约 1.1 MB），下载到 `/tmp/data/shakespeare.txt`（或用环境变量 `DATA` 指定路径）：

```bash
curl -o /tmp/data/shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
pip install regex          # GPT-2 的预切分正则需要 \p{L}
pip install tiktoken datasets   # 只有 prepare_data.py 用 GPT-2 分词器或 FineWeb-Edu 时需要
```

| 文件 | 内容 |
|---|---|
| `bpe.py` | 字节级 BPE（GPT-2 风格的正则预切分）：训练、编码、解码 |
| `basics_exp.py` | 实验：BPE 词表大小与序列长度；n-gram 语言模型（n = 1..6）的训练和验证损失；n-gram 采样。CPU 约 1 分钟 |
| `basics_figs.py` | 画图，输出到 `assets/llm-basics/` |
| `gpt2.py` | GPT-2（模块名和官方 checkpoint 一致，124,439,808 参数）、生成、`from_pretrained` |
| `train_shakespeare.py` | 小 GPT（6 层、d=192、289 万参数）在 Tiny Shakespeare + BPE-1024 上训练。`python train_shakespeare.py main 2000`（CPU 约 18 分钟）；`nomask 1000` 是去掉因果掩码的对照（约 9 分钟） |
| `prepare_data.py` | 数据准备：原始文本 → 分词（GPT-2 的 tiktoken 或自己的 BPE-1024）→ 每篇文档前加 `<\|endoftext\|>` 拼成一条 token 流 → uint16 分片（`val_000000.npy`、`train_*.npy`）+ `meta.json`。`shakespeare` 几秒；`fineweb` 是 FineWeb-Edu sample-10BT，约 100 亿 token、20 GB，输出到 `code/data/`（在 Mac 上用 `--max_tokens 3000000 --shard_size 1000000` 试过，约 5 秒） |
| `train_gpt2.py` | 完整训练脚本：DataLoaderLite（顺序 / 随机窗口）、梯度累积、bf16、评估、生成、日志、checkpoint 和 `--resume`。`--preset tiny`（CPU 约 20 分钟）或 `--preset gpt2-124m`（单卡几天） |
| `train_checks.py` | 梯度累积等价于大 batch、bf16 autocast 对损失的影响，几秒 |
| `gpt2_numpy.py` | 不用 autograd、手写每一层反向传播的 NumPy GPT-2（线性层、交叉熵、GELU、LayerNorm、因果注意力、残差、embedding）。`check`：逐层和整个模型的梯度与 PyTorch autograd 对照（float64），几秒；`train`：同样的初始化和 batch，手写反向 + NumPy AdamW 与 PyTorch 并排训练 300 步，CPU 约 2 分钟 |
| `llama.py` | Llama 结构（RMSNorm、RoPE、SwiGLU、GQA、无偏置）+ KV Cache；参数名和 Hugging Face `LlamaForCausalLM` 一致，`from_pretrained` 直接加载 SmolLM2 等；每一处改动都有开关，方便做对比 |
| `llama_checks.py` | 和 Hugging Face Llama 对 logits、KV Cache 生成一致性、RoPE 相对位置、参数量（需要 `pip install transformers`，不下载权重），几秒 |
| `llama_exp.py` | 从 GPT-2 逐项换成 Llama 的对比（`ladder`，7 次训练，CPU 约 40 分钟）、长度外推（`extrap`）、KV Cache 速度（`kvcache`），输出到 `assets/gpt2-to-llama/` |
| `gpt_figs.py` | 训练曲线，输出到 `assets/gpt2-from-scratch/` |
| `verify_pretrained.py` | 加载官方 GPT-2 124M 权重，和 Hugging Face 的实现逐个 logit 对比并生成文本（需要网络和 `pip install transformers`） |
