"""Metallic-roughness PBR shading in NumPy (3D generation series, post 5b).

    python pbr_shading.py check     # BRDF sanity checks, < 2 s
    python pbr_shading.py run       # ~3 s -> assets/3dgen-pbr/pbr_shading.json and figures

1. A material chart: a sphere rendered with metallic in {0, 1} and roughness 0.1 ... 0.9.
2. Baked lighting: a sphere's appearance under light A used as an RGB texture, re-rendered under
   light B, compared with re-rendering the true albedo + material under light B.
3. Naive delighting: albedo = image / (n . l) with the light known. Exact for a matte surface,
   wrong wherever specular reflection matters (shiny, metallic).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "assets", "3dgen-pbr")
RES = 200


# ---------------------------------------------------------------- BRDF (glTF metallic-roughness)
def ggx_d(nh, a):
    a2 = a * a
    return a2 / (np.pi * (nh * nh * (a2 - 1) + 1) ** 2)


def smith_g(nv, nl, a):
    k = a / 2                                            # Schlick-GGX approximation of Smith G
    return (nv / (nv * (1 - k) + k)) * (nl / (nl * (1 - k) + k))


def fresnel(vh, f0):
    return f0 + (1 - f0) * (1 - vh)[..., None] ** 5


def shade(n, v, l, base, metallic, rough, light=3.0, ambient=0.08):
    """Outgoing radiance for a directional light of intensity `light` plus a constant ambient term.
    n, v, l: (..., 3) unit vectors; base: (..., 3); metallic, rough: (...) in [0, 1]."""
    h = v + l; h /= np.linalg.norm(h, axis=-1, keepdims=True)
    nl = np.clip((n * l).sum(-1), 0, 1); nv = np.clip((n * v).sum(-1), 1e-4, 1)
    nh = np.clip((n * h).sum(-1), 0, 1); vh = np.clip((v * h).sum(-1), 0, 1)
    a = np.maximum(rough, 0.03) ** 2                     # alpha = roughness^2 (glTF convention)
    f0 = 0.04 * (1 - metallic[..., None]) + base * metallic[..., None]
    F = fresnel(vh, f0)
    spec = (ggx_d(nh, a) * smith_g(nv, nl, a) / (4 * nv * np.maximum(nl, 1e-4)))[..., None] * F
    diff = (1 - F) * (1 - metallic[..., None]) * base / np.pi
    return (diff + spec) * (light * nl)[..., None] + ambient * base


def sphere():
    g = (np.arange(RES) + 0.5) / RES * 2 - 1
    X, Y = np.meshgrid(g, -g, indexing="xy")
    m = X ** 2 + Y ** 2 < 1
    n = np.stack([X, Y, np.sqrt(np.clip(1 - X ** 2 - Y ** 2, 0, 1))], -1)
    return n, m


def unit(x):
    x = np.asarray(x, float); return x / np.linalg.norm(x)


def checker_albedo(n):
    th = np.arctan2(n[..., 0], n[..., 2]); ph = np.arcsin(np.clip(n[..., 1], -1, 1))
    c = ((np.floor(th / 0.35) + np.floor(ph / 0.35)) % 2)[..., None]
    return 0.75 * c * np.array([0.8, 0.35, 0.2]) + (1 - c) * np.array([0.25, 0.5, 0.75])


V = np.array([0, 0, 1.0])


def run():
    os.makedirs(OUT, exist_ok=True)
    n, m = sphere()
    v = np.broadcast_to(V, n.shape)
    res = {}
    # 1. material chart
    LA = unit([-0.5, 0.6, 0.65])
    chart = {}
    for met in [0.0, 1.0]:
        for r in [0.1, 0.3, 0.5, 0.7, 0.9]:
            img = shade(n, v, np.broadcast_to(LA, n.shape), np.broadcast_to([0.8, 0.55, 0.3], n.shape),
                        np.full(n.shape[:2], met), np.full(n.shape[:2], r))
            chart[(met, r)] = np.where(m[..., None], img, 1.0)
    # 2. baked lighting: photo under A used as texture, shown under B
    base = checker_albedo(n)
    met, rough = np.full(n.shape[:2], 0.0), np.full(n.shape[:2], 0.35)
    photo_A = shade(n, v, np.broadcast_to(LA, n.shape), base, met, rough)
    baked = {}
    for name, LB in {"same": LA, "side": unit([0.8, 0.1, 0.6]), "below": unit([0.2, -0.8, 0.55])}.items():
        truth = shade(n, v, np.broadcast_to(LB, n.shape), base, met, rough)
        # texture = photo_A treated as albedo, then shaded again under B (what an RGB-only asset does)
        relit_baked = shade(n, v, np.broadcast_to(LB, n.shape), np.clip(photo_A, 0, 1), met, rough)
        # texture = photo_A shown unlit (emissive), common for baked assets
        err = lambda a: float(np.sqrt(((np.clip(a, 0, 1) - np.clip(truth, 0, 1)) ** 2)[m].mean()))
        res.setdefault("baked", {})[name] = {"rgb_texture_relit": err(relit_baked),
                                             "rgb_texture_unlit": err(photo_A), "pbr": 0.0}
        baked[name] = (truth, relit_baked)
    # 3. naive delighting vs roughness and metallic (light known, Lambert assumption)
    nl = np.clip((n * LA).sum(-1), 0, 1)
    lit = m & (nl > 0.2)
    deli = {}
    for metv in [0.0, 1.0]:
        for r in [0.1, 0.3, 0.5, 0.7, 0.9]:
            img = shade(n, v, np.broadcast_to(LA, n.shape), base, np.full(n.shape[:2], metv),
                        np.full(n.shape[:2], r), ambient=0.0)
            est = img / (3.0 * nl[..., None] / np.pi + 1e-6)      # invert the Lambert term
            deli[f"metallic_{metv:.0f}_rough_{r}"] = float(np.sqrt(((est - base) ** 2)[lit].mean()))
            if (metv, r) == (0.0, 0.1):
                deli_img = (img, np.where(lit[..., None], est, 0.5))
    res["delight_rmse"] = deli
    json.dump(res, open(os.path.join(OUT, "pbr_shading.json"), "w"), indent=1)
    figs(chart, base, photo_A, baked, deli_img, m)
    return res


def figs(chart, base, photo_A, baked, deli_img, m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
    show = lambda a, img, t: (a.imshow(np.clip(np.where(m[..., None], img, 1), 0, 1) ** (1 / 2.2)),
                              a.set_title(t, fontsize=10), a.set_xticks([]), a.set_yticks([]))
    fig, ax = plt.subplots(2, 5, figsize=(11, 4.8))
    for i, met in enumerate([0.0, 1.0]):
        for j, r in enumerate([0.1, 0.3, 0.5, 0.7, 0.9]):
            show(ax[i, j], chart[(met, r)], f"metallic {met:.0f}, roughness {r}")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "chart.png"), dpi=130); plt.close()

    fig, ax = plt.subplots(2, 4, figsize=(10, 6.0))
    show(ax[0, 0], base, "albedo（真值）")
    show(ax[1, 0], photo_A, "光源 A 下的照片\n（RGB 贴图管线会烤进贴图）")
    for j, name in enumerate(["same", "side", "below"]):
        lab = {"same": "光源 A", "side": "光源 B（侧面）", "below": "光源 C（下方）"}[name]
        show(ax[0, j + 1], baked[name][0], f"{lab}：albedo + 材质")
        show(ax[1, j + 1], baked[name][1], f"{lab}：烤进光照的贴图")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "baked.png"), dpi=130); plt.close()

    fig, ax = plt.subplots(1, 3, figsize=(8, 3.5))
    show(ax[0], base, "albedo（真值）")
    show(ax[1], deli_img[0], "非金属、roughness 0.1\n的照片")
    show(ax[2], deli_img[1], "除以漫反射项得到的“albedo”\n（灰色：背光区无法恢复）")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "delight.png"), dpi=130); plt.close()


def check():
    # energy: a white Lambertian plane lit head-on with light 1 reflects 1/pi * 1 per steradian
    n = np.array([[0, 0, 1.0]]); l = n.copy(); v = n.copy()
    out = shade(n, v, l, np.ones((1, 3)), np.zeros(1), np.ones(1), light=1.0, ambient=0)
    F0 = 0.04
    assert out[0, 0] > (1 - F0) / np.pi * 0.99                # diffuse part, plus a small specular lobe
    # GGX D integrates to 1 over the hemisphere when weighted by cos(theta_h)
    th = np.linspace(0, np.pi / 2, 20001)
    for a in [0.1, 0.5, 0.9]:
        integ = np.trapezoid(ggx_d(np.cos(th), a) * np.cos(th) * np.sin(th) * 2 * np.pi, th)
        assert abs(integ - 1) < 1e-3, (a, integ)
    # a metal has no diffuse term and its reflectance at normal incidence equals base colour
    f = fresnel(np.ones(1), np.array([[0.9, 0.6, 0.2]]))
    assert np.allclose(f, [[0.9, 0.6, 0.2]])
    print("all checks passed")


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "check") == "check":
        check()
    else:
        print(json.dumps(run(), indent=1))
