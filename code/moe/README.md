# moe/：混合专家模型

对应博客文章 [混合专家模型 MoE](https://chaowang15.github.io/deep-learning/moe/)。复用 `../llm/` 的 `llama.py`（模型）和 `train_gpt2.py`（DataLoaderLite），数据和 [从 GPT-2 到 Llama](https://chaowang15.github.io/deep-learning/gpt2-to-llama/) 的实验相同：

```bash
cd ../llm && python prepare_data.py shakespeare --tokenizer bpe1024   # 一次，生成 ../data/shakespeare_bpe1024/
```

| 文件 | 内容 |
|---|---|
| `moe.py` | `MoE` 层：线性路由、top-k 门控（先 top-k 再 softmax）、按专家排序的分发和 `index_add_` 合并、可选共享专家和容量因子；负载均衡 `balance="none" / "aux" / "bias"`（Switch 辅助损失 / DeepSeek-V3 无辅助损失偏置），可选 router z-loss。`MoELlama` 把每层的 FFN 换成 MoE；`active_params` 数总参数和激活参数 |
| `moe_checks.py` | 分发实现和逐 token 循环一致、辅助损失的取值、容量截断、实验模型和 Mixtral 8x7B 的参数量，几秒 |
| `moe_exp.py` | `run NAME [STEPS]`：`dense512`、`dense2048`、`moe_aux`、`moe_none`、`moe_bias`、`moe_bias10`、`moe_fine`，600 步各 6–10 分钟（CPU 4 线程）；`figs` 画图。输出到 `../../assets/moe/` |
