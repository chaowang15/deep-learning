"""Figures for /triplane/:  python figs.py   (after train.py all and fit2d.py; plotting only, seconds)"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import grids  # noqa: F401  (puts ../nerf on the path)
import nerf

os.chdir(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "font.sans-serif": ["WenQuanYi Zen Hei", "PingFang SC", "DejaVu Sans"], "axes.unicode_minus": False})
OUT = "../../assets/triplane/"
ORDER = ["mlp", "voxel", "hash", "hash_occ", "triplane", "triplane_prod"]
LABEL = {"mlp": "NeRF MLP", "voxel": "稠密体素", "hash": "哈希网格", "hash_occ": "哈希网格 + 占据网格",
         "triplane": "Triplane（求和）", "triplane_prod": "Triplane（相乘）"}
COL = {"mlp": "#344054", "voxel": "#edae49", "hash": "#2f5d8a", "hash_occ": "#9bb7d4",
       "triplane": "#d1495b", "triplane_prod": "#00798c"}
NAMES = [n for n in ORDER if os.path.exists(OUT + f"{n}.json")]
res = {n: json.load(open(OUT + f"{n}.json")) for n in NAMES}

# 1. test PSNR against training time (and against steps)
if NAMES:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for n in NAMES:
        c = res[n]["curve"]
        lab = f"{LABEL[n]}（{res[n]['params'] / 1e6:.2f}M，{res[n]['test_psnr']:.2f} dB）"
        ax[0].plot([r[1] for r in c], [r[3] for r in c], color=COL[n], lw=1.5, label=lab)
        ax[1].plot([r[0] for r in c], [r[3] for r in c], color=COL[n], lw=1.5)
    ax[0].set_xscale("log"); ax[0].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"$10^{{{round(math.log10(v))}}}$")); ax[0].set_xlabel("训练时间（秒，不含评测，对数轴）")
    ax[1].set_xlabel("训练步数")
    for a in ax:
        a.set_ylabel("测试 PSNR (dB，2 个视角)"); a.grid(alpha=0.25)
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT + "curves.png", dpi=160); plt.close(fig)

# 2. one test view: colour and depth for every setting
ck = {n: torch.load(f"ckpt/{n}.pt") for n in NAMES if os.path.exists(f"ckpt/{n}.pt")}
if ck:
    data = torch.load("../nerf/data/scene.pt")
    v = int(os.environ.get("VIEW", "0"))
    gt_d = data["test"]["depths"][v].clone()
    gt_d[~torch.isfinite(gt_d)] = nerf.FAR
    lo, hi = gt_d.min().item(), nerf.FAR
    names = [n for n in ORDER if n in ck]
    fig, ax = plt.subplots(2, 1 + len(names), figsize=(1.8 * (1 + len(names)), 3.9))
    ax[0, 0].imshow(data["test"]["images"][v]); ax[0, 0].set_title("真实图像")
    ax[1, 0].imshow(gt_d, cmap="viridis_r", vmin=lo, vmax=hi)
    for c, n in enumerate(names, 1):
        rgb, dep, _ = ck[n]["renders"][v]
        ax[0, c].imshow(rgb); ax[0, c].set_title(LABEL[n], fontsize=9)
        ax[1, c].imshow(dep, cmap="viridis_r", vmin=lo, vmax=hi)
        ax[0, c].set_xlabel(f"{res[n]['test_psnr_each'][v]:.1f} dB", fontsize=9)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    ax[0, 0].set_ylabel("颜色"); ax[1, 0].set_ylabel("深度")
    fig.tight_layout(); fig.savefig(OUT + "renders.png", dpi=160); plt.close(fig)

# 3. the 2D experiment: fits and PSNR curves
if os.path.exists("ckpt/fit2d.pt"):
    fz = torch.load("ckpt/fit2d.pt"); fr = json.load(open(OUT + "fit2d.json"))
    show = ["pe6", "pe10", "hash", "hash_T10", "hash_fine"]
    lab2 = {"pe6": "位置编码 L=6", "pe10": "位置编码 L=10", "hash": "哈希 T=$2^{14}$",
            "hash_T10": "哈希 T=$2^{10}$", "hash_fine": "哈希 N_max=512"}
    fig = plt.figure(figsize=(13, 2.9))
    gs = fig.add_gridspec(1, len(show) + 2, width_ratios=[1] * (len(show) + 1) + [1.6])
    a = fig.add_subplot(gs[0]); a.imshow(fz["img"][64:192, 64:192]); a.set_title("目标（中间部分）")
    a.axis("off")
    for k, n in enumerate(show, 1):
        a = fig.add_subplot(gs[k]); a.imshow(fz["preds"][n][64:192, 64:192].clamp(0, 1)); a.axis("off")
        a.set_title(lab2[n], fontsize=9)
        a.text(0.5, -0.06, f"留出 {fr[n]['test_psnr']:.1f} dB", transform=a.transAxes, ha="center",
               va="top", fontsize=8.5)
    a = fig.add_subplot(gs[-1])
    for n, col in zip(show, ["#98a2b3", "#344054", "#2f5d8a", "#d1495b", "#edae49"]):
        c = fr[n]["curve"]
        a.plot([r[0] for r in c], [r[3] for r in c], color=col, lw=1.4, label=lab2[n])
    a.set_xlabel("训练步数"); a.set_ylabel("留出像素 PSNR (dB)")
    a.legend(frameon=False, fontsize=7.5); a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(OUT + "fit2d.png", dpi=160); plt.close(fig)
print("saved", OUT)
