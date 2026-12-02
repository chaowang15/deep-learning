"""Figures for texture_bake.py (run `python texture_bake.py run` first; reads /tmp/texture_bake_figs.npz)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import texture_bake as T

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
D = np.load("/tmp/texture_bake_figs.npz")


def show(a, img, title, mask=None):
    im = np.clip(img, 0, 1).transpose(1, 0, 2)          # rows = v, cols = u
    if mask is not None:
        im = np.where(mask.T[..., None], im, np.array([1.0, 0, 1.0]))
    a.imshow(im, origin="lower", extent=[0, 1, 0, 1], interpolation="nearest")
    a.set_title(title, fontsize=10); a.set_xticks([0, 1]); a.set_yticks([0, 1])


def fig_views():
    fig, ax = plt.subplots(1, 4, figsize=(10, 2.8))
    for i, a in enumerate(ax):
        a.imshow(np.clip(D["views"][i], 0, 1).transpose(1, 0, 2), origin="lower")
        a.set_xticks([]); a.set_yticks([]); a.set_title(f"视角 {i + 1}", fontsize=10)
    plt.suptitle("“生成”的多视角图像：每个视角的光照方向和色调略有不同", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(T.OUT, "views.png"), dpi=130); plt.close()


def fig_atlas():
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
    show(ax[0], D["gt"], "真值 albedo")
    show(ax[1], D["t0"], "8 视角、一致，等权平均")
    show(ax[2], D["t4"], "8 视角、一致，(n·v)⁴ 加权")
    show(ax[3], D["ti"], "8 视角、不一致，(n·v)⁴ 加权")
    for a in ax:
        a.set_xlabel("u（绕环一周）", fontsize=9)
    ax[0].set_ylabel("v（绕管一周；v = 0 和 1 是内侧）", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(T.OUT, "atlas.png"), dpi=130); plt.close()


def fig_fill():
    r = lambda x: np.roll(x, x.shape[1] // 2, axis=1)    # put the seam (v = 0 / 1) in the middle
    fig, ax = plt.subplots(4, 1, figsize=(9, 7.2))
    show(ax[0], r(D["gt"]), "真值")
    show(ax[1], r(D["tex4"]), "6 个视角烘焙的结果（品红：没有视角看到的 texel）", r(D["cov4"]))
    show(ax[2], r(D["fill_uv"]), "在 UV 图里用相邻 texel 填补（不能跨过接缝）")
    show(ax[3], r(D["fill_3d"]), "在表面上用三维空间里的相邻 texel 填补")
    for a in ax:
        a.set_ylim(0.4, 0.6); a.set_aspect("auto"); a.set_yticks([0.5]); a.set_yticklabels(["接缝"])
    plt.tight_layout()
    plt.savefig(os.path.join(T.OUT, "fill.png"), dpi=130); plt.close()


if __name__ == "__main__":
    fig_views(); fig_atlas(); fig_fill(); print("ok")
