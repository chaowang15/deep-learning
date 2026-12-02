"""Figures for sparse_voxels.py (run `python sparse_voxels.py run` first). ~2 s."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sparse_voxels as S

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
res = json.load(open(os.path.join(S.OUT, "sparse_voxels.json")))
LABEL = {"sphere": "球", "torus": "圆环", "plate": "开放的方形薄片", "beads": "150 个小球"}


def fig_counts():
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ns = np.array([r["n"] for r in res["sphere"]["levels"]])
    ax.plot(ns, ns ** 3, "k--", lw=1, label="稠密网格 n³")
    for name in S.SHAPES:
        a = [r["active"] for r in res[name]["levels"]]
        ax.plot(ns, a, "o-", ms=4, label=LABEL[name])
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("分辨率 n"); ax.set_ylabel("体素个数")
    ax.set_title("活跃体素随分辨率的增长（斜率约为 2）", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(os.path.join(S.OUT, "active_counts.png"), dpi=130)
    plt.close()


def fig_pruning():
    """z-slice through the torus: active voxels at 16, 32, 64 and the children that were tested."""
    lv = S.coarse_to_fine(S.d_torus, n_max=64)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.7))
    for a, n in zip(ax, [16, 32, 64]):
        h = 2.0 / n
        act = lv[n]["active"]
        k = n // 2                                     # the slab just above z = 0
        if n > 16:
            par = lv[n // 2]["active"]
            tested = (par[:, None, :] * 2 + S.CHILD[None]).reshape(-1, 3)
            t = tested[tested[:, 2] == k]
            for i, j, _ in t:
                a.add_patch(plt.Rectangle((-1 + i * h, -1 + j * h), h, h, fc="#fde8e8", ec="#e0b4b4", lw=0.3))
        s = act[act[:, 2] == k]
        for i, j, _ in s:
            a.add_patch(plt.Rectangle((-1 + i * h, -1 + j * h), h, h, fc="#2f5d8a", ec="white", lw=0.3))
        th = np.linspace(0, 2 * np.pi, 200)
        z = -1 + (k + 0.5) * h
        for R in [0.55 - np.sqrt(max(0.2 ** 2 - z ** 2, 0)), 0.55 + np.sqrt(max(0.2 ** 2 - z ** 2, 0))]:
            a.plot(R * np.cos(th), R * np.sin(th), color="#b42318", lw=0.8)
        a.set_xlim(-1, 1); a.set_ylim(-1, 1); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"n = {n}：切片中活跃 {len(s)} 个", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(S.OUT, "pruning.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    fig_counts()
    fig_pruning()
    print("ok")
