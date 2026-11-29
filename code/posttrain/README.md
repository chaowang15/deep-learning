# posttrain：后训练实战（SFT 和 DPO）

文章：[后训练实战：SFT 和 DPO](https://chaowang15.github.io/deep-learning/sft-dpo/)。

模型是 [`../llm/llama.py`](../llm/llama.py) 里的小 Llama（d=192，4 层，约 180 万参数），任务是三种可以程序判对错的技能：三位数加法、单词反转、字母排序。

| 文件 | 内容 |
|---|---|
| `toy.py` | 词表（字符 + `<|user|>`、`<|assistant|>`、`<|end|>`）、任务生成、问法、判对错 |
| `common.py` | 建模型、存取 checkpoint、批量生成、准确率统计 |
| `pretrain.py` | 预训练：原始事实 + 30% 的 `Q: ... A:` 行，写出 `base.pt` |
| `sft.py` | 对话模板、只在回答上算损失（标签 −100）、右侧 padding、SFT 训练、对话评测 |
| `dpo.py` | 采样构造偏好对、序列对数概率、DPO 损失和指标、参考模型对数概率、DPO 训练 |
| `exp.py` | 文章里的实验：`sft`、`dpo`（干净示范，第 8.1 节）、`noisy`（25% 示范有错，第 8.2 节）、`figs` |

## 运行

```bash
cd code/posttrain
python pretrain.py            # 约 18 分钟（4 核 CPU）
python exp.py sft             # base model 三种问法 + SFT / no_mask / no_end
python exp.py noisy           # 主实验：DPO β=0.1/0.5、加 SFT 项、过度训练、RFT
python exp.py dpo             # 对照：干净示范上的 DPO
python exp.py figs            # 画图，并把结果 JSON 复制到 assets/sft-dpo/
```

checkpoint 和中间结果写到 `$RUNS`（默认 `/tmp/posttrain`），不进 git。`ONLY=<名字> python exp.py noisy` 只补跑一个实验。
