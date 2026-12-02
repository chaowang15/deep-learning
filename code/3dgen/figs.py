"""Figures for the 3D generation overview, drawn from assets/3dgen-overview/toy2d.json.

    python toy2d.py run && python figs.py
    FIG_LANG=en python figs.py      # English versions, <name>-en.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from toy2d import MU_A, PRIOR_C, PRIOR_U, log_prob_t

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Hiragino Sans GB", "Arial Unicode MS",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "assets", "3dgen-overview")
# FIG_LANG=en writes English versions of the figures that have Chinese labels, as <name>-en.png.
FIG_EN = os.environ.get("FIG_LANG") == "en"


def tr(zh, en):
    return en if FIG_EN else zh


def figpath(name):
    return os.path.join(FIG, name.replace(".png", "-en.png") if FIG_EN else name)


res = json.load(open(os.path.join(FIG, "toy2d.json")))
L = 4.6
g = np.linspace(-L, L, 300)
X, Y = np.meshgrid(g, g)
P = np.stack([X.ravel(), Y.ravel()], 1)
dens_c = np.exp(log_prob_t(P, PRIOR_C, 1.0, 0.0)[0]).reshape(X.shape)
dens_u = np.exp(log_prob_t(P, PRIOR_U, 1.0, 0.0)[0]).reshape(X.shape)


def background(ax):
    ax.contourf(X, Y, dens_c, levels=8, cmap="Blues", alpha=0.55)
    ax.contour(X, Y, dens_u - 0.5 * dens_c, levels=3, colors="#b0b0b0", linewidths=0.7,
               linestyles="--")
    ax.add_patch(plt.Circle((0, 0), 1.6, fill=False, ls=":", lw=0.8, color="#555555"))
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def particles():
    rng = np.random.default_rng(7)
    k = rng.choice(3, 128, p=[0.5, 0.3, 0.2])
    ref = MU_A[k] + 0.3 * rng.standard_normal((128, 2))
    panels = [
        (tr("真实分布 p(x | y) 的 128 个样本", "128 samples of p(x | y)"), ref, None),
        ("SDS, w = 1", None, "sds_w1"),
        ("SDS, w = 7.5", None, "sds_w7.5"),
        ("SDS, w = 100", None, "sds_w100"),
        (tr("SDS, w = 1，t ≤ 0.5", "SDS, w = 1, t ≤ 0.5"), None, "sds_w1_tmax0.5"),
        ("VSD, w = 1", None, "vsd_w1"),
        ("VSD, w = 7.5", None, "vsd_w7.5"),
        (tr("VSD, w = 1，均匀初始化", "VSD, w = 1, uniform init"), None, "vsd_w1_uniform"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8))
    for ax, (title, pts, key) in zip(axes.ravel(), panels):
        background(ax)
        if key is not None:
            r = res["runs"][key]
            pts = np.array(r["final"])
            fr = " / ".join(f"{v:.2f}" for v in r["mode_frac"])
            note = tr(f"三个峰的占比 {fr}\n峰内标准差 {np.mean(r['within_std']):.3f}"
                      f"，径向偏移 {r['mean_radial_offset']:+.2f}",
                      f"mode shares {fr}\nwithin-mode std {np.mean(r['within_std']):.3f}, "
                      f"radial {r['mean_radial_offset']:+.2f}")
        else:
            note = tr("三个峰的权重 0.50 / 0.30 / 0.20\n峰内标准差 0.300",
                      "mode weights 0.50 / 0.30 / 0.20\nwithin-mode std 0.300")
        color = "#c2410c" if (key or "").startswith("sds") else "#15803d"
        if key is None:
            color = "#1f2937"
        ax.scatter(pts[:, 0], pts[:, 1], s=9, c=color, alpha=0.75, lw=0)
        ax.set_title(title, fontsize=11)
        ax.text(0.03, 0.03, note, transform=ax.transAxes, fontsize=8.5, va="bottom",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d0d5dd", alpha=0.9))
    fig.tight_layout()
    fig.savefig(figpath("toy2d_particles.png"), dpi=130)
    plt.close(fig)


def sweep():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for method, color, label in (("sds", "#c2410c", "SDS"), ("vsd", "#15803d", "VSD")):
        rows = res["sweep"][method]
        w = [r["w"] for r in rows]
        axes[0].plot(w, [r["mean_radial_offset"] for r in rows], "o-", color=color, label=label)
        axes[1].plot(w, [r["within_std"] for r in rows], "o-", color=color, label=label)
    axes[0].axhline(0, color="#667085", lw=0.8, ls="--")
    axes[0].set_ylabel(tr("平均径向偏移（>0：被推到环外）", "mean radial offset (> 0: pushed out)"))
    axes[1].axhline(0.3, color="#667085", lw=0.8, ls="--")
    axes[1].text(1.05, 0.283, tr("真实分布 0.3", "true 0.3"), fontsize=9, color="#667085")
    axes[1].set_ylabel(tr("峰内标准差", "within-mode std"))
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 4, 7.5, 15, 30, 60, 100])
        ax.set_xticklabels(["1", "2", "4", "7.5", "15", "30", "60", "100"])
        ax.set_xlabel(tr("CFG 尺度 w（全站写法，w = 1 是普通条件生成）",
                         "CFG scale w (site convention, w = 1 is plain conditional)"))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(figpath("toy2d_cfg.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    particles()
    sweep()
    print("figures written to", FIG)
