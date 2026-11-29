# metrics：生成模型的评测指标

文章：[生成模型的评测：FID、IS 与精确率召回率](https://chaowang15.github.io/deep-learning/metrics/)。

| 文件 | 内容 |
|---|---|
| `metrics.py` | 指标本身：`inception_score`、`fid`（`gaussian_stats` + `frechet_distance`）、`kid`（无偏 MMD²，三次多项式核）、`precision_recall`（k 近邻，k = 3） |
| `metrics_exp.py` | 实验：训练一个小 CNN 当特征提取器，用加噪、模糊、丢类别、50 张图等“假生成器”比较各指标，以及 FID / KID 随样本数的变化 |

## 运行

```bash
cd code/metrics
python metrics_exp.py        # 约 1 分钟（4 核 CPU），需要 code/data/FashionMNIST
python metrics_exp.py figs   # 只用已有结果重画图
```

结果 JSON 写到 `$RUNS`（默认 `/tmp/metrics`），图和 JSON 复制到 `assets/metrics/`。依赖 `scipy`（矩阵平方根）。

容器里下载不到 Inception-v3 权重，所以特征提取器是在 FashionMNIST 上训练的小 CNN（128 维特征，10 类 softmax）。公式和用 Inception 时完全一样，但数值不能和论文里的 FID 比。
