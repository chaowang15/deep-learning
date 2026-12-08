"""Figures for the diffusion-study and ddpm-from-scratch posts (pure numpy, < 1 s).

    python code/diffusion/scripts/theory_figs.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "../../../assets")
BLUE, ORANGE, GREEN, PURPLE = "#2f5d8a", "#b5651d", "#3f7a4f", "#6a4c93"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def linear_alpha_bars(T, beta_start=1e-4, beta_end=0.02):
    return np.cumprod(1 - np.linspace(beta_start, beta_end, T))


def cosine_alpha_bars(T, s=0.008):
    # Improved DDPM: ᾱ_t = f(t)/f(0)，f(t) = cos²((t/T + s)/(1 + s) · π/2)，β_t 截断到 0.999
    t = np.arange(T + 1)
    f = np.cos((t / T + s) / (1 + s) * np.pi / 2) ** 2
    ab = f[1:] / f[0]
    betas = np.clip(1 - ab / np.concatenate([[1.0], ab[:-1]]), 0, 0.999)
    return np.cumprod(1 - betas)


# 1. diffusion-study：线性和余弦 schedule 的信号系数与 log SNR
T = 1000
t = np.arange(1, T + 1)
lin, cos = linear_alpha_bars(T), cosine_alpha_bars(T)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(t, np.sqrt(lin), color=ORANGE, label="linear  (DDPM)")
ax[0].plot(t, np.sqrt(cos), color=BLUE, label="cosine  (Improved DDPM)")
ax[0].set_xlabel("t"); ax[0].set_ylabel(r"signal coefficient $\sqrt{\bar\alpha_t}$")
ax[0].set_title("How much of x0 is left"); ax[0].legend(frameon=False)
ax[1].plot(t, np.log10(lin / (1 - lin)), color=ORANGE, label="linear")
ax[1].plot(t, np.log10(cos / (1 - cos)), color=BLUE, label="cosine")
ax[1].axhline(0, color="#98a2b3", lw=0.8, ls="--")
ax[1].set_ylim(-6, 5)
ax[1].set_xlabel("t"); ax[1].set_ylabel(r"$\log_{10}\,\mathrm{SNR}(t)$")
ax[1].set_title(r"SNR $=\bar\alpha_t/(1-\bar\alpha_t)$"); ax[1].legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "diffusion-study/alpha-bar-linear-vs-cosine.png"), dpi=300)
plt.close(fig)

# 2. ddpm-from-scratch：网络输出误差传到 x̂0 时的放大倍数（T = 300）
T = 300
t = np.arange(1, T + 1)
ab = linear_alpha_bars(T)
a, s = np.sqrt(ab), np.sqrt(1 - ab)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(t, s / a, color=ORANGE, label=r"predict $\epsilon$:  $s_t / a_t$")
ax.plot(t, s, color=BLUE, label=r"predict $v$:  $s_t$")
ax.plot(t, np.ones_like(t, dtype=float), color=GREEN, ls="--", label=r"predict $x_0$:  1")
ax.annotate(f"{s[-1] / a[-1]:.1f}x at t = {T}", (T, s[-1] / a[-1]), textcoords="offset points",
            xytext=(-95, -4), fontsize=9, color=ORANGE)
ax.set_yscale("log"); ax.set_xlabel("t"); ax.set_ylabel(r"error gain on $\hat x_0$")
ax.set_title("Error amplification by prediction target (T = 300)")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "ddpm-from-scratch/error-amplification.png"), dpi=300)
plt.close(fig)
print("saved")
