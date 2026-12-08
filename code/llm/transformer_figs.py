"""Sinusoidal positional-encoding figure for the transformer-study post (pure numpy, < 1 s).

    python code/llm/transformer_figs.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "../../assets/transformer-study")
BLUE, ORANGE = "#2f5d8a", "#b5651d"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def positional_encoding(max_len, d):
    # PE[pos, 2i] = sin(pos / 10000^(2i/d))，PE[pos, 2i+1] = cos(pos / 10000^(2i/d))
    pos = np.arange(max_len)[:, None]
    omega = 1.0 / 10000 ** (np.arange(0, d, 2) / d)
    pe = np.zeros((max_len, d))
    pe[:, 0::2] = np.sin(pos * omega)
    pe[:, 1::2] = np.cos(pos * omega)
    return pe


d = 128
pe = positional_encoding(100, d)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.35, 1]})
im = ax[0].imshow(pe, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
ax[0].set_xlabel("embedding dimension"); ax[0].set_ylabel("position pos")
ax[0].set_title(f"PE for 100 positions, d = {d}")
fig.colorbar(im, ax=ax[0], fraction=0.04)

# 两个位置编码的点积只取决于距离 k：Σ_i cos(ω_i k)
k = np.arange(-60, 61)
pe_big = positional_encoding(300, d)
for p0, c, ls in [(80, BLUE, "-"), (200, ORANGE, "--")]:
    ax[1].plot(k, pe_big[p0 + k] @ pe_big[p0], color=c, ls=ls, label=f"pos = {p0}")
ax[1].set_xlabel("offset k"); ax[1].set_ylabel(r"$PE_{pos}^\top PE_{pos+k}$")
ax[1].set_title("Dot product depends only on k")
ax[1].legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "positional-encoding.png"), dpi=300)
print("saved")
