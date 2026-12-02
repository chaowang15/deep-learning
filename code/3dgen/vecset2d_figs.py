"""Figures and attention statistics for vecset2d.py (run `python vecset2d.py run` first).

    python vecset2d_figs.py     # ~20 s; writes PNGs to assets/3dgen-vecset/ and adds "attention" to vecset2d.json
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import vecset2d as V

OUT = V.OUT
RES = 128
g = np.linspace(-1, 1, RES, dtype=np.float32)
G = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)


def load(name):
    res = json.load(open(os.path.join(OUT, "vecset2d.json")))
    m = V.VecSetVAE(**res[name]["cfg"])
    m.load_state_dict(torch.load(f"/tmp/vecset2d_{name}.pt"))
    m.eval()
    return m


def field(model, X):
    with torch.no_grad():
        z, _, _ = model.encode(X[None], sample=False)
        return model.decode(z, torch.tensor(G)[None])[0][0].numpy().reshape(RES, RES)


def head_weights(model, X):
    """Per-head attention of every grid point over the M latents: (heads, RES*RES, M)."""
    with torch.no_grad():
        z, _, _ = model.encode(X[None], sample=False)
        x = model.from_z(z)
        for b in model.blocks:
            x = b(x)
        q = model.dec.nq(model.embed(torch.tensor(G)[None]))
        kv = model.dec.nkv(x)
        _, w = model.dec.attn(q, kv, kv, need_weights=True, average_attn_weights=False)
    return w[0].numpy()


def fig_recon(test):
    names = ["m4", "m16", "m64"]
    models = {n: load(n) for n in names}
    idx = [0, 3, 7, 12]
    fig, ax = plt.subplots(len(idx), 1 + len(names), figsize=(2.3 * (1 + len(names)), 2.3 * len(idx)))
    for r, i in enumerate(idx):
        X, prims = test[0][i], test[3][i]
        gt = V.sdf_shape(G, prims).reshape(RES, RES)
        cols = [("真值", gt)] + [(f"M = {n[1:]}", field(models[n], X)) for n in names]
        for c, (title, f) in enumerate(cols):
            a = ax[r, c]
            a.contourf(g, g, (f < 0).T, levels=[0.5, 1.5], colors=["#c9d9ec"])
            a.contour(g, g, gt.T, levels=[0], colors=["#202124"], linewidths=0.8, linestyles="--")
            a.contour(g, g, f.T, levels=[0], colors=["#2f5d8a"], linewidths=1.3)
            if c == 0:
                a.scatter(X[:, 0], X[:, 1], s=1.5, c="#b42318")
            a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
            if r == 0:
                a.set_title(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "recon.png"), dpi=130)
    plt.close()


def attention_stats(model, test, n=30):
    """For a point-query model: how often the latent with the largest (head-averaged) attention is the
    one whose FPS anchor is nearest to the query point, and the effective number of latents per head."""
    hit, eff, eff_near = [], [], []
    for i in range(n):
        X = test[0][i]
        anchors = X[V.fps(X[None], model.m)[0]].numpy()
        w = head_weights(model, X)                                   # (H, K, M)
        near = np.abs(V.sdf_shape(G, test[3][i])) < 0.1
        wa = w.mean(0)
        nearest = np.argmin(((G[:, None] - anchors[None]) ** 2).sum(-1), 1)
        hit.append((wa.argmax(1) == nearest)[near].mean())
        e = 1.0 / (w ** 2).sum(-1)                                     # (H, K) effective number of latents
        eff.append(e.mean(1)); eff_near.append(e[:, near].mean(1))
    return {"argmax_is_nearest_anchor": float(np.mean(hit)),
            "effective_latents_per_head": np.mean(eff, 0).round(2).tolist(),
            "effective_latents_per_head_near_surface": np.mean(eff_near, 0).round(2).tolist()}


def fig_attention(test):
    model = load("m16")
    i = 3
    X, prims = test[0][i], test[3][i]
    anchors = X[V.fps(X[None], model.m)[0]].numpy()
    w = head_weights(model, X)                                       # (H, K, M)
    wa = w.mean(0)
    gt = V.sdf_shape(G, prims).reshape(RES, RES)
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.9))
    a = ax[0]
    a.imshow(wa.argmax(1).reshape(RES, RES).T, origin="lower", extent=[-1, 1, -1, 1], cmap=cmap,
             vmin=0, vmax=19, alpha=0.55, interpolation="nearest")
    a.contour(g, g, gt.T, levels=[0], colors=["#202124"], linewidths=1)
    a.scatter(anchors[:, 0], anchors[:, 1], c=[cmap(k) for k in range(model.m)], s=40, edgecolors="k", linewidths=0.6)
    a.set_title("每个位置注意力最大的 latent\n（圆点：该 latent 的 FPS 起点）", fontsize=10)
    for c, qi in enumerate([np.argmin(((G - p) ** 2).sum(-1)) for p in [anchors[2] * 1.0, np.array([0.9, -0.9])]]):
        a = ax[1 + c]
        a.contour(g, g, gt.T, levels=[0], colors=["#202124"], linewidths=1)
        sc = a.scatter(anchors[:, 0], anchors[:, 1], c=wa[qi], s=30 + 900 * wa[qi], cmap="viridis",
                       vmin=0, vmax=wa[qi].max(), edgecolors="k", linewidths=0.5)
        a.plot(*G[qi], marker="*", color="#b42318", markersize=14)
        a.set_title(f"查询点 ({G[qi][0]:.2f}, {G[qi][1]:.2f}) 对 16 个 latent 的权重\n（点越大权重越大）", fontsize=10)
        plt.colorbar(sc, ax=a, fraction=0.046)
    for a in ax:
        a.set_xlim(-1, 1); a.set_ylim(-1, 1); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "attention.png"), dpi=130)
    plt.close()


def fig_curves():
    res = json.load(open(os.path.join(OUT, "vecset2d.json")))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    names = ["m4", "m16", "m64", "m16_c32", "m16_learned"]
    labels = ["M=4", "M=16", "M=64", "M=16, C0=32", "M=16, 可学习查询"]
    ax[0].bar(range(len(names)), [res[n]["iou"] for n in names], color="#2f5d8a")
    ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(labels, rotation=20, fontsize=9)
    ax[0].set_ylim(0.7, 1.0); ax[0].set_title("测试集 IoU", fontsize=10)
    for n, lab in zip(names, labels):
        c = np.array(res[n]["curve"])
        ax[1].plot(c[:, 0], c[:, 1], label=lab)
    ax[1].set_yscale("log"); ax[1].set_xlabel("训练步数"); ax[1].set_title("训练损失（TSDF 的 L1）", fontsize=10)
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "curves.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "PingFang SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    test = V.make_set(100, seed=2)
    fig_recon(test)
    fig_attention(test)
    fig_curves()
    stats = {n: attention_stats(load(n), test) for n in ["m4", "m16", "m64"]}
    path = os.path.join(OUT, "vecset2d.json")
    res = json.load(open(path))
    res["attention"] = stats
    json.dump(res, open(path, "w"), indent=1)
    print(json.dumps(stats, indent=1))
