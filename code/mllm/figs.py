"""Figures for the LLaVA post -> assets/llava/."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import shapes

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets/llava")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "font.sans-serif": ["WenQuanYi Zen Hei", "PingFang SC", "DejaVu Sans"]})

# 1. examples of the shapes world
d = shapes.make_dataset(6, 10_000 + 5, ["describe"])
fig, axs = plt.subplots(1, 6, figsize=(11, 2.6))
for ax, img, sc in zip(axs, d["img"], d["scene"]):
    ax.imshow(img.permute(1, 2, 0).numpy(), interpolation="nearest")
    for k in (8, 16, 24):
        ax.axhline(k - 0.5, color="#555", lw=0.4); ax.axvline(k - 0.5, color="#555", lw=0.4)
    ax.set_xticks([]); ax.set_yticks([])
    cap = shapes.caption(sc).replace(" , ", "\n")
    ax.set_title(cap, fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/shapes_world.png", dpi=150)

# 2. stage-2 loss curves: with vs without stage 1
R = json.load(open(f"{OUT}/results.json"))
fig, ax = plt.subplots(figsize=(6, 3.2))
for name, lab, c in [("main", "先第一阶段对齐（600 步）", "#2f5d8a"), ("no_stage1", "跳过第一阶段", "#b5651d"),
                     ("frozen_llm", "第二阶段冻结 LLM", "#3f7a4f")]:
    if name in R:
        s, l = zip(*R[name]["stage2_curve"])
        ax.plot(s, l, label=lab, color=c, lw=1.4)
ax.set_yscale("log"); ax.set_xlabel("第二阶段步数"); ax.set_ylabel("训练损失（回答 token）")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT}/stage2_curves.png", dpi=150)
print("ok")
