"""Figures for the post "从 mesh 到训练数据，再从场回到 mesh" (assets/3dgen-mesh/).

    python contour.py run && python contour_figs.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from contour import (LO, HI, OUT, N_DISK, dual_contour, dual_contour_2d, marching_squares, mc,
                     sample_grid, sdf_box, sdf_sphere, udf_disk)

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GRAY = "#2f6db5", "#d9822b", "#888888"


def sdf_square(p, h=0.5, deg=25.0):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    q = np.abs(p @ R) - h
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def fig_2d():
    n = 10
    F, h = sample_grid(sdf_square, n, dim=2)
    ms = marching_squares(F, h)
    dc = dual_contour_2d(sdf_square, n)
    xs = np.linspace(LO, HI, n + 1)
    g = np.linspace(LO, HI, 400)
    X, Y = np.meshgrid(g, g, indexing="ij")
    S = sdf_square(np.stack([X, Y], -1))
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    for ax, segs, title, col in ((axs[0], ms, "Marching Squares：顶点在网格边上", BLUE),
                                 (axs[1], dc, "Dual Contouring：顶点在格子内部（QEF）", ORANGE)):
        for x in xs:
            ax.plot([x, x], [LO, HI], color="#dddddd", lw=0.8, zorder=0)
            ax.plot([LO, HI], [x, x], color="#dddddd", lw=0.8, zorder=0)
        ax.contour(X, Y, S, levels=[0], colors=[GRAY], linewidths=1.2, linestyles="--")
        P = np.stack(np.meshgrid(xs, xs, indexing="ij"), -1).reshape(-1, 2)
        ins = F.ravel() < 0
        ax.scatter(P[ins, 0], P[ins, 1], s=10, c="k", zorder=3)
        ax.scatter(P[~ins, 0], P[~ins, 1], s=10, facecolors="white", edgecolors="#999999", zorder=3)
        for a, b in segs:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=2.2, zorder=4)
        pts = segs.reshape(-1, 2)
        ax.scatter(pts[:, 0], pts[:, 1], s=16, color=col, zorder=5)
        ax.set_title(title, fontsize=12)
        ax.set_aspect("equal"); ax.set_xlim(-0.95, 0.95); ax.set_ylim(-0.95, 0.95)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ms_vs_dc_2d.png"), dpi=150)
    plt.close(fig)


def draw_mesh(ax, v, f, title, elev=40, azim=-120):
    tri = v[f]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12
    e, a = np.radians(elev), np.radians(azim)
    cam = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    light = cam + np.array([0.3, 0.2, 0.6]); light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(nrm @ light, 0, 1)
    cols = np.clip(np.outer(shade, [0.80, 0.86, 0.95]), 0, 1)
    pc = Poly3DCollection(tri, facecolors=cols, edgecolors=(0.2, 0.2, 0.2, 0.35), linewidths=0.3)
    ax.add_collection3d(pc)
    for s in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        s(-0.72, 0.72)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.set_title(title, fontsize=12)


def fig_cube():
    n = 16
    vm, fm = mc(sdf_box, n)
    vd, fd, _ = dual_contour(sdf_box, n)
    fig = plt.figure(figsize=(10, 5))
    draw_mesh(fig.add_subplot(1, 2, 1, projection="3d"), vm, fm, f"Marching Cubes，{n}³")
    draw_mesh(fig.add_subplot(1, 2, 2, projection="3d"), vd, fd, f"Dual Contouring，{n}³")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.95, wspace=0)
    fig.savefig(os.path.join(OUT, "mc_vs_dc_cube.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_curves():
    res = json.load(open(os.path.join(OUT, "contour.json")))
    ns = [16, 32, 64]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    items = [("edge_err", "棱边上的点到 mesh 的平均距离"), ("normal_mean_deg", "面法线的平均角度误差（度）"),
             ("chamfer", "Chamfer 距离")]
    for ax, (k, title) in zip(axs, items):
        for m, col, lab in (("mc", BLUE, "Marching Cubes"), ("dc", ORANGE, "Dual Contouring")):
            ax.plot(ns, [res["box"][str(n)][m][k] for n in ns], "o-", color=col, label=lab)
            if k != "edge_err":
                ax.plot(ns, [res["sphere"][str(n)][m][k] for n in ns], "o--", color=col, alpha=0.5,
                        label=lab + "（球）")
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns)
        ax.set_xlabel("网格分辨率 n（n³ 个格子）"); ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=9); axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "mc_vs_dc_curves.png"), dpi=150)
    plt.close(fig)


def fig_udf():
    """Slice through the disk (plane spanned by N_DISK and an in-plane direction) and through the sphere."""
    n = 64; h = (HI - LO) / n
    u = np.cross(N_DISK, [0, 0, 1.0]); u /= np.linalg.norm(u)
    g = np.linspace(-0.9, 0.9, 500)
    A, B = np.meshgrid(g, g, indexing="ij")
    P = A[..., None] * u + B[..., None] * N_DISK
    D = udf_disk(P)
    Q = np.stack([A, B, np.zeros_like(A)], -1)
    S = np.abs(sdf_sphere(Q))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, F, title, gt in ((axs[0], D, "开放的圆盘：UDF 的等值面是一个“薄饼”", "disk"),
                             (axs[1], S, "封闭的球：UDF 的等值面是内外两层", "sphere")):
        im = ax.imshow(F.T, origin="lower", extent=[g[0], g[-1], g[0], g[-1]], cmap="Blues_r", vmin=0, vmax=0.5)
        ax.contour(A, B, F, levels=[h], colors=[ORANGE], linewidths=1.8)
        ax.contour(A, B, F, levels=[1e-3], colors=["k"], linewidths=1.0, linestyles="--")
        ax.set_title(title, fontsize=12); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axs, shrink=0.8, label="UDF 值")
    fig.savefig(os.path.join(OUT, "udf_double_layer.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_2d(); fig_cube(); fig_curves(); fig_udf()
    print("figures written to", OUT)
