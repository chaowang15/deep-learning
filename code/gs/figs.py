"""Figures for /3dgs/.

    python figs.py schematic   # illustration of splatting and the EWA linearization, seconds
    python figs.py results     # after train_gs.py: renders, curves, table (plotting only)
    SUFFIX=_torch python figs.py results     # the same for the runs with --backend torch
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from gs import covariance, project, render  # noqa: E402
from camera import intrinsics, look_at  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "assets", "3dgs")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "font.sans-serif": ["WenQuanYi Zen Hei", "PingFang SC", "Arial Unicode MS",
                                         "Heiti TC", "DejaVu Sans"], "axes.unicode_minus": False})
LABEL = {"full": "完整", "no_densify": "无密度控制", "sh0": "球谐 0 阶", "random_init": "随机初始化"}
COL = {"full": "#2f5d8a", "no_densify": "#d1495b", "sh0": "#edae49", "random_init": "#00798c"}


def ellipse(ax, mu, cov, k, **kw):
    t = torch.linspace(0, 2 * math.pi, 200, dtype=cov.dtype)
    L = torch.linalg.cholesky(cov)
    pts = mu + k * torch.stack([t.cos(), t.sin()], -1) @ L.T
    ax.plot(pts[:, 0], pts[:, 1], **kw)


def schematic():
    torch.manual_seed(0)
    W = H = 64
    K = intrinsics(W, H, 40.0)
    c2w = look_at((0.0, -3.0, 0.0), (0.0, 0.0, 0.0))
    w2c = torch.linalg.inv(c2w)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.7))
    # (a) five anisotropic Gaussians rendered by gs.render, with their 3 sigma ellipses
    g = {"means": torch.tensor([[-0.45, 0.0, 0.2], [0.35, 0.3, 0.25], [0.1, -0.2, -0.35],
                                [-0.2, 0.5, -0.1], [0.5, -0.4, -0.3]], dtype=torch.float64),
         "log_scales": torch.log(0.6 * torch.tensor([[0.35, 0.06, 0.08], [0.2, 0.2, 0.05], [0.12, 0.1, 0.5],
                                               [0.25, 0.25, 0.25], [0.05, 0.3, 0.07]],
                                              dtype=torch.float64)),
         "quats": torch.tensor([[0.9, 0.0, 0.4, 0.0], [1.0, 0.3, 0.0, 0.2], [0.8, 0.0, 0.0, 0.6],
                                [1.0, 0, 0, 0], [0.7, 0.2, 0.7, 0.0]], dtype=torch.float64),
         "opacity_logit": torch.logit(torch.tensor([0.9, 0.8, 0.85, 0.5, 0.95], dtype=torch.float64)),
         "sh": torch.zeros(5, 1, 3, dtype=torch.float64)}
    rgb = torch.tensor([[0.85, 0.2, 0.2], [0.2, 0.35, 0.85], [0.95, 0.75, 0.15], [0.3, 0.7, 0.4],
                        [0.6, 0.3, 0.7]], dtype=torch.float64)
    g["sh"][:, 0] = (rgb - 0.5) / 0.28209479177387814
    r = render(g, K, c2w, W, H, 0, torch.ones(3, dtype=torch.float64))
    ax[0].imshow(r["image"].clamp(0, 1).numpy(), extent=(0, W, H, 0))
    uv, c2, _, _ = project(g["means"], covariance(g["log_scales"], g["quats"]), K, w2c, W, H)
    for i in range(5):
        ellipse(ax[0], uv[i], c2[i], 3, color="k", lw=0.6, ls="--")
    ax[0].set_xlim(0, W); ax[0].set_ylim(H, 0)
    ax[0].set_title("五个高斯投影后 α 混合（虚线：3σ 椭圆）", fontsize=9.5)
    ax[0].set_xlabel("u（像素）"); ax[0].set_ylabel("v（像素）")
    # (b, c) Monte Carlo samples of the 3D Gaussian, projected exactly, vs the EWA ellipse
    W2 = H2 = 100
    K2 = intrinsics(W2, H2, 40.0)
    c2w2 = look_at((2.0, -1.5, 1.2), (0.0, 0.0, 0.0))
    w2c2 = torch.linalg.inv(c2w2)
    q = torch.tensor([[0.9, 0.3, -0.2, 0.25]], dtype=torch.float64)
    base = torch.log(torch.tensor([[1.0, 0.4, 0.2]], dtype=torch.float64))
    cases = [(0.05, 2.0, "小高斯（最长轴 0.05）：线性化几乎精确"),
             (0.45, 1.6, "大而近的高斯（最长轴 0.45）：线性化有偏差")]
    for a, (scale, dist, title) in zip(ax[1:], cases):
        mu = (c2w2[:3, 3] + dist * c2w2[:3, 2] + 0.25 * dist * c2w2[:3, 0])[None]
        Sig = covariance(base + math.log(scale), q)
        uv, cv, _, _ = project(mu, Sig, K2, w2c2, W2, H2, eps2d=0.0)
        X = mu + torch.randn(20000, 3, dtype=torch.float64) @ torch.linalg.cholesky(Sig[0]).T
        Xc = X @ w2c2[:3, :3].T + w2c2[:3, 3]
        Xc = Xc[Xc[:, 2] > 0.05]
        px = Xc[:, :2] / Xc[:, 2:] * K2[0, 0] + 50.0
        a.scatter(px[:, 0], px[:, 1], s=0.3, alpha=0.25, color="#667085", rasterized=True)
        emp = torch.cov(px.T)
        for k in (1, 2, 3):
            ellipse(a, uv[0], cv[0], k, color="#b42318", lw=1.2)
            ellipse(a, px.mean(0), emp, k, color="#2f5d8a", lw=1.0, ls="--")
        a.plot(*uv[0].tolist(), "+", color="#b42318", ms=9)
        sd = cv[0].diagonal().sqrt()
        a.set_xlim(uv[0, 0] - 4 * sd[0], uv[0, 0] + 4 * sd[0])
        a.set_ylim(uv[0, 1] + 4 * sd[1], uv[0, 1] - 4 * sd[1])
        a.set_aspect("equal")
        a.set_title(title, fontsize=9.5)
        a.set_xlabel("u（像素）")
    ax[2].plot([], [], color="#b42318", label=r"$JW\Sigma W^\top J^\top$（EWA）")
    ax[2].plot([], [], color="#2f5d8a", ls="--", label="样本的经验协方差")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.legend(*ax[2].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=2,
               loc="lower center", bbox_to_anchor=(0.68, 0.0))
    fig.savefig(os.path.join(OUT, "splat_ewa.png"), dpi=150)
    print("saved splat_ewa.png")


def results():
    sys.path.insert(0, os.path.join(HERE, "..", "nerf"))
    sfx = os.environ.get("SUFFIX", "")                  # "" = gsplat runs, "_torch" = gs.py
    names = [n for n in LABEL if os.path.exists(os.path.join(OUT, f"{n}{sfx}.json"))]
    res = {n: json.load(open(os.path.join(OUT, f"{n}{sfx}.json"))) for n in names}
    ck = {n: torch.load(os.path.join(HERE, "ckpt", f"{n}{sfx}.pt")) for n in names}
    data = torch.load(os.path.join(HERE, "..", "nerf", "data", "scene.pt"))
    views = [int(v) for v in os.environ.get("VIEWS", "0,3").split(",")]
    fig, ax = plt.subplots(len(views), 1 + len(names), figsize=(1.9 * (1 + len(names)), 2.0 * len(views)))
    for r, v in enumerate(views):
        ax[r, 0].imshow(data["test"]["images"][v].numpy()); ax[r, 0].set_title("真实图像" if r == 0 else "")
        for c, n in enumerate(names):
            ax[r, c + 1].imshow(ck[n]["renders"][v].numpy())
            if r == 0:
                ax[r, c + 1].set_title(LABEL[n])
            ax[r, c + 1].set_xlabel(f"{res[n]['test_psnr_each'][v]:.2f} dB", fontsize=8)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"renders{sfx}.png"), dpi=150)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for n in names:
        cv = res[n]["curve"]
        ax[0].plot([c[0] for c in cv], [c[1] for c in cv], color=COL[n], label=LABEL[n])
        ax[1].plot([c[0] for c in cv], [c[2] for c in cv], color=COL[n], label=LABEL[n])
    nerf_json = os.path.join(OUT, "..", "nerf", "full.json")
    if os.path.exists(nerf_json):
        ax[0].axhline(json.load(open(nerf_json))["test_psnr"], color="k", ls=":", label="NeRF（完整）")
    ax[0].set_xlabel("步数"); ax[0].set_ylabel("测试 PSNR（2 个视角，dB）"); ax[0].legend(frameon=False, fontsize=8)
    ax[1].set_xlabel("步数"); ax[1].set_ylabel("高斯个数"); ax[1].set_yscale("log")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"curves{sfx}.png"), dpi=150)
    print("| 设置 | 测试 PSNR | SSIM | 高斯个数 | 训练时间 | 渲染一张 |")
    for n in names:
        r = res[n]
        print(f"| {LABEL[n]} | {r['test_psnr']:.2f} | {r['test_ssim']:.4f} | {r['n_gaussians']} | "
              f"{r['train_seconds']} s | {r['render_ms']:.1f} ms |")


if __name__ == "__main__":
    torch.set_num_threads(2)
    os.makedirs(OUT, exist_ok=True)
    {"schematic": schematic, "results": results}[sys.argv[1] if len(sys.argv) > 1 else "schematic"]()
