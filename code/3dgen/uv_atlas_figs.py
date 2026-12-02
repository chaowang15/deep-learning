"""Figures for the UV / texture post. Run after `python uv_atlas.py run` (reads /tmp/uv_atlas_figs.pkl)."""
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import Triangulation

from uv_atlas import OUT, bilinear, colour_field, dilate, implicit, mip, vertex_normals

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
IMG = 300


def surface_samples(V, F, n, seed=0):
    rng = np.random.default_rng(seed)
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    t = rng.choice(len(F), n, p=a / a.sum())
    r = rng.dirichlet([1, 1, 1], n)
    return t, r, (V[F[t]] * r[..., None]).sum(1)


def splat(P, C, d, img=IMG, span=1.15):
    """Orthographic splat render looking along -d: front-most samples per pixel, averaged."""
    d = d / np.linalg.norm(d)
    up = np.array([0, 1.0, 0]); x = np.cross(up, d); x /= np.linalg.norm(x); y = np.cross(d, x)
    px = ((P @ x) / span * 0.5 + 0.5) * img; py = (0.5 - (P @ y) / span * 0.5) * img; z = P @ d
    ix, iy = np.clip(px.astype(int), 0, img - 1), np.clip(py.astype(int), 0, img - 1)
    flat = iy * img + ix
    zb = np.full(img * img, -np.inf); np.maximum.at(zb, flat, z)
    vis = z >= zb[flat] - 0.015
    out = np.zeros((img * img, 3)); cnt = np.zeros(img * img)
    np.add.at(out, flat[vis], C[vis]); np.add.at(cnt, flat[vis], 1)
    out = out / np.maximum(cnt, 1)[:, None]; out[cnt == 0] = 1.0
    return out.reshape(img, img, 3)


def checker(uv, k):
    c = ((np.floor(uv[:, 0] * k) + np.floor(uv[:, 1] * k)) % 2)[:, None]
    return c * np.array([0.92, 0.92, 0.92]) + (1 - c) * np.array([0.2, 0.35, 0.6])


def clean(a):
    a.set_xticks([]); a.set_yticks([])


def fig_unwrap(chart):
    Vc, Fc, planar, UVl = chart
    from uv_atlas import distortion
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 6.8))
    t, r, P = surface_samples(Vc, Fc, 2_500_000)
    for i, (name, UV) in enumerate([("平面投影", planar), ("LSCM", UVl)]):
        U = (UV - UV.min(0)) / np.ptp(UV, 0).max()
        conf, area, _, _ = distortion(Vc, Fc, UV)
        tri = Triangulation(U[:, 0], U[:, 1], Fc)
        im = ax[i, 0].tripcolor(tri, np.log2(area), cmap="RdBu_r", vmin=-1.5, vmax=1.5)
        ax[i, 0].set_aspect("equal"); clean(ax[i, 0]); ax[i, 0].set_title(f"{name}：UV 布局（颜色 = 面积比 log2）", fontsize=9.5)
        ax[i, 1].tripcolor(tri, conf, cmap="magma_r", vmin=1, vmax=3)
        ax[i, 1].set_aspect("equal"); clean(ax[i, 1]); ax[i, 1].set_title(f"{name}：角度失真 σ1/σ2", fontsize=9.5)
        uvs = (U[Fc[t]] * r[..., None]).sum(1)
        ax[i, 2].imshow(splat(P, checker(uvs, 14), np.array([0.55, 0.25, 0.8]))); clean(ax[i, 2])
        ax[i, 2].set_title(f"{name}：棋盘格贴回曲面", fontsize=9.5)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "unwrap.png"), dpi=130); plt.close()


def fig_atlas(atlas):
    V, F, keep = atlas
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 7.0))
    for j, (key, title) in enumerate([("cost_2", "干净的 mesh，默认参数"), ("cost_0.02", "干净的 mesh，max_cost 0.02"),
                                      ("noise_0.03", "加了法向噪声的 mesh")]):
        Vm, xa = keep[key]
        cols = rng.random((xa["n_charts"], 3)) * 0.7 + 0.25
        t, r, P = surface_samples(Vm, F, 2_500_000)
        ax[0, j].imshow(splat(P, cols[xa["chart"][t]], np.array([0.5, 0.3, 0.8]))); clean(ax[0, j])
        ax[0, j].set_title(f"{title}：{xa['n_charts']} 块", fontsize=9.5)
        UV = xa["UV"] * [xa["W"], xa["H"]]
        for c in range(xa["n_charts"]):
            f = xa["F"][xa["chart"] == c]
            ax[1, j].add_collection(matplotlib.collections.PolyCollection(UV[f], facecolors=cols[c], edgecolors="none"))
        ax[1, j].set_xlim(0, xa["W"]); ax[1, j].set_ylim(xa["H"], 0); ax[1, j].set_aspect("equal"); clean(ax[1, j])
        ax[1, j].set_title(f"图集 {xa['W']}×{xa['H']}，利用率 {xa['utilization']:.0%}", fontsize=9.5)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "atlas.png"), dpi=130); plt.close()


def fig_repack(rep):
    texA, mA, UVa = rep["A"]
    moved, mB, UVb, Hb = rep["move"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.8), gridspec_kw={"width_ratios": [1, 1]})
    ax[0].imshow(np.where(mA[..., None], texA, 1)); ax[0].set_title("原图集 A（xatlas 打包）", fontsize=10); clean(ax[0])
    ax[1].imshow(np.where(mB[..., None], moved, 1)); ax[1].set_title("重新排序后的图集 B（逐块整数平移）", fontsize=10); clean(ax[1])
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "repack.png"), dpi=130); plt.close()
    # zoomed crops: truth, after one sub-texel move and back, after 8 round trips
    ys, xs = np.nonzero(mA)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    crop = lambda a: a[cy - 30:cy + 30, cx - 30:cx + 30]
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.4))
    ax[0].imshow(crop(texA), interpolation="nearest"); ax[0].set_title("原贴图（局部放大）", fontsize=10); clean(ax[0])
    ax[1].imshow(crop(np.clip(rep["trip8"], 0, 1)), interpolation="nearest")
    ax[1].set_title("来回迁移 8 次之后", fontsize=10); clean(ax[1])
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "roundtrip.png"), dpi=130); plt.close()


def fig_bake(bs):
    imgs, m = bs
    ys, xs = np.nonzero(m)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.4))
    for a, (k, t) in zip(ax, [("truth", "直接在三维里采样（真值）"), ("points_100k", "10 万个带颜色的点 → 贴图"),
                             ("vertex_2562", "2562 个顶点色 → 贴图")]):
        im = imgs[k]
        if k == "vertex_2562":                           # different atlas: show its own centre
            mm = im.sum(-1) > 0; yy, xx = np.nonzero(mm); c2 = (int(np.median(yy)), int(np.median(xx)))
        else:
            c2 = (cy, cx)
        a.imshow(np.clip(im[c2[0] - 40:c2[0] + 40, c2[1] - 40:c2[1] + 40], 0, 1), interpolation="nearest")
        a.set_title(t, fontsize=10); clean(a)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "bake.png"), dpi=130); plt.close()


def fig_padding(tex, mask, res):
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.6))
    m3_naive = tex * mask[..., None]
    t8, tm8 = dilate(tex, mask, 8); t8 = t8 * tm8[..., None]
    for _ in range(3):
        m3_naive = mip(m3_naive); t8 = mip(t8)
    ax[0].imshow(np.clip(m3_naive, 0, 1), interpolation="nearest"); ax[0].set_title("第 3 级 mipmap，不加 padding", fontsize=10)
    ax[1].imshow(np.clip(t8, 0, 1), interpolation="nearest"); ax[1].set_title("第 3 级 mipmap，先向外扩 8 个 texel", fontsize=10)
    clean(ax[0]); clean(ax[1])
    for pad in ["0", "2", "4", "8", "16"]:
        L = sorted(res[pad], key=int)
        ax[2].plot([int(l) for l in L], [res[pad][l] for l in L], "o-", label=f"padding {pad}")
    ax[2].set_xlabel("mipmap 级别"); ax[2].set_ylabel("图块内的 RMSE"); ax[2].set_xticks([1, 2, 3, 4])
    ax[2].legend(fontsize=8); ax[2].set_title("背景色渗进图块的程度", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "padding.png"), dpi=130); plt.close()


def fig_normal(nb):
    V, F, xa, nmaps, m = nb
    from uv_atlas import texel_points
    Fx, Vx = xa["F"], V[xa["vmap"]]
    VN = vertex_normals(V, F)[xa["vmap"]]
    W, H = xa["W"], xa["H"]; UV = xa["UV"] * [W, H]
    nm, _ = dilate(nmaps[0.08], m, 4)
    t, r, P = surface_samples(Vx, Fx, 2_500_000)
    n = (VN[Fx[t]] * r[..., None]).sum(1); n /= np.linalg.norm(n, axis=1, keepdims=True)
    uv = (UV[Fx[t]] * r[..., None]).sum(1)
    L = np.array([-0.4, 0.5, 0.77]); L /= np.linalg.norm(L)
    shade = lambda nn: (0.15 + 0.85 * np.clip(nn @ L, 0, 1))[:, None] * np.array([0.85, 0.8, 0.75])
    view = np.array([0.3, 0.2, 1.0])
    nn512 = bilinear(nm, uv); nn512 /= np.linalg.norm(nn512, axis=1, keepdims=True)
    small, sm = nm, m
    while small.shape[1] > 64:
        small, sm = mip(small, sm)
    small, _ = dilate(small, sm, 2)
    nn64 = bilinear(small, uv * small.shape[1] / W); nn64 /= np.linalg.norm(nn64, axis=1, keepdims=True)
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
    ax[0].imshow(np.where(m[..., None], 0.5 + 0.5 * nmaps[0.08], 1)); ax[0].set_title("烘焙出的法线贴图（物体空间）", fontsize=10)
    ax[1].imshow(splat(P, shade(n), view)); ax[1].set_title("低模（320 个面），顶点法线", fontsize=10)
    ax[2].imshow(splat(P, shade(nn64), view)); ax[2].set_title("低模 + 64² 法线贴图", fontsize=10)
    ax[3].imshow(splat(P, shade(nn512), view)); ax[3].set_title("低模 + 512² 法线贴图", fontsize=10)
    for a in ax:
        clean(a)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "normalmap.png"), dpi=130); plt.close()


if __name__ == "__main__":
    figs = pickle.load(open("/tmp/uv_atlas_figs.pkl", "rb"))
    res = json.load(open(os.path.join(OUT, "uv_atlas.json")))
    fig_unwrap(figs["chart"])
    fig_atlas(figs["atlas"])
    fig_repack(figs["repack"])
    fig_bake(figs["bake_sources"])
    texA, mA, _ = figs["repack"]["A"]
    fig_padding(texA, mA, res["padding"])
    fig_normal(figs["normal_bake"])
    print("figures written to", OUT)
