"""Figure for post 6: patch traversal on a flat mesh, tokens per face, sequence length.

  python mesh_tokens.py run && python mesh_tokens_figs.py   # -> assets/3dgen-assets/tokens.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.spatial import Delaunay

import mesh_tokens as mt

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK SC", "DejaVu Sans"]
for f in []:
    if "wqy-zenhei" in f.lower():
        font_manager.fontManager.addfont(f)

plt.rcParams["axes.unicode_minus"] = False

res = json.load(open(os.path.join(mt.OUT, "mesh_tokens.json")))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1, 1.25, 1.1]))

# (a) patch traversal on a flat Delaunay disc
rng = np.random.default_rng(3)
pts = rng.uniform(-1, 1, (400, 2)); pts = pts[np.linalg.norm(pts, axis=1) < 1][:90]
F = Delaunay(pts).simplices
F = np.array([f if (lambda u, v: u[0] * v[1] - u[1] * v[0])(pts[f[1]] - pts[f[0]], pts[f[2]] - pts[f[0]]) > 0 else f[[0, 2, 1]] for f in F])
V3 = np.c_[pts, np.zeros(len(pts))]
P = mt.patches(F, len(pts))
cmap = plt.get_cmap("tab20")
a = ax[0]
for k, (c, chain) in enumerate(P):
    col = cmap(k % 20)
    for i in range(len(chain) - 1):
        tri = pts[[c, chain[i], chain[i + 1]]]
        a.fill(tri[:, 0], tri[:, 1], color=col, alpha=0.75, lw=0)
    a.plot(*pts[c], "k.", ms=6)
a.triplot(pts[:, 0], pts[:, 1], F, color="w", lw=0.6)
a.set_aspect("equal"); a.axis("off")
a.set_title("(a) 按“中心顶点 + 一圈邻居”分块：%d 个面 → %d 块\n黑点是每块的中心，每块只写一次中心" % (len(F), len(P)), fontsize=11)

# (b) tokens per face
T = [r for r in res["tokens"]]
names = ["8 个盒子的椅子", "500 面", "2k 面", "8k 面", "30k 面", "82k 面（稠密）"]
keys = [("naive", "朴素（9）", "#9aa4b2"), ("strip", "相邻面接力", "#7fb3d5"),
        ("patch", "分块", "#f0b27a"), ("strip_block", "接力 + 块坐标", "#2e86c1"),
        ("patch_block", "分块 + 块坐标", "#d35400")]
x = np.arange(len(T)); w = 0.16
b = ax[1]
for j, (k, lab, col) in enumerate(keys):
    b.bar(x + (j - 2) * w, [r[k + "_per_face"] for r in T], w, color=col, label=lab)
b.set_xticks(x); b.set_xticklabels(names, fontsize=9, rotation=15)
b.set_ylabel("每个面的 token 数"); b.set_ylim(0, 12)
b.legend(fontsize=8.5, ncol=3, loc="upper center", frameon=False)
b.set_title("(b) 同一个 mesh 的五种写法（9 bit 坐标，块边长 32）", fontsize=11)
b.grid(axis="y", alpha=0.3)

# (c) sequence length vs faces
c = ax[2]
Fn = np.array([r["faces"] for r in T[1:]])
for k, lab, col in (keys[0], keys[2], keys[4]):
    c.loglog(Fn, [r[k] for r in T[1:]], "o-", color=col, label=lab)
c.axhline(9000, color="k", ls="--", lw=1); c.text(Fn[-2], 6200, "9k token 上下文", fontsize=9)
c.axvline(800, color="#888", ls=":", lw=1); c.text(830, 1.3e3, "MeshAnything\n的 800 面上限", fontsize=8.5, color="#555")
c.set_xlabel("面数"); c.set_ylabel("序列长度（token）")
c.legend(fontsize=8.5, frameon=False, loc="upper left")
c.set_title("(c) 序列长度和上下文长度", fontsize=11)
c.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig(os.path.join(mt.OUT, "tokens.png"), dpi=150)
print("saved")
