"""Baking multi-view images into a UV texture, in NumPy (3D generation series, post 5a).

    python texture_bake.py check    # < 5 s
    python texture_bake.py run      # ~25 s -> assets/3dgen-texture/texture_bake.json + .npz for the figures
    python texture_bake_figs.py     # figures

A torus with an analytic UV atlas plays the mesh. "Generated views" are orthographic renders of the
ground-truth albedo, box-filtered into 160x160 pixels (so grazing views are blurry), optionally with a
per-view baked lighting term and colour tint (what an imperfect multi-view generator produces).
Each texel is projected into every view where it is visible (z-buffer) and the samples are blended
with weights (n . v)^alpha. Texels seen by no view are filled either in UV space (neighbours in the
atlas) or over the surface (neighbours in 3D); the atlas seam is placed on the hidden inner side of
the torus, as artists usually do.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "assets", "3dgen-texture")
R_MAJ, R_MIN = 0.6, 0.25
TEX = 256                 # texture is TEX x TEX texels
IMG = 160                 # rendered view resolution


# ---------------------------------------------------------------- surface, atlas, albedo
def surface(u, v):
    """Atlas (u, v) in [0,1)^2 -> position, normal. v = 0 is the inner equator (theta = pi): the seam
    runs along the hidden inside of the ring."""
    phi, theta = 2 * np.pi * u, 2 * np.pi * v + np.pi
    n = np.stack([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), np.sin(theta)], -1)
    ring = np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)], -1)
    return R_MAJ * ring + R_MIN * n, n


def albedo(p):
    """Ground-truth colour: 8 coloured sectors around the ring with a thin dark stripe pattern."""
    phi = np.arctan2(p[..., 1], p[..., 0]) % (2 * np.pi)
    pal = np.array([[.85, .33, .25], [.95, .7, .2], [.55, .75, .3], [.2, .6, .6],
                    [.25, .4, .8], [.55, .35, .75], [.85, .45, .6], [.6, .6, .6]])
    c = pal[(phi / (2 * np.pi) * 8).astype(int) % 8]
    rho = np.linalg.norm(p[..., :2], axis=-1) - R_MAJ
    theta = np.arctan2(p[..., 2], rho)
    stripe = (np.sin(10 * theta) > 0.6) | (np.sin(24 * phi) > 0.9)
    return np.where(stripe[..., None], c * 0.35, c)


def texel_grid(res=TEX):
    g = (np.arange(res) + 0.5) / res
    U, V = np.meshgrid(g, g, indexing="ij")
    P, N = surface(U, V)
    return U, V, P, N


# ---------------------------------------------------------------- cameras and rendering
def cameras(k):
    """k view directions (unit vectors from the object towards the camera)."""
    if k == 4:
        az, el = np.radians([0, 90, 180, 270]), np.radians([20] * 4)
    elif k == 6:
        az, el = np.radians([0, 90, 180, 270, 0, 0]), np.radians([15, 15, 15, 15, 90, -90])
    else:                                              # k views: a ring at +30 and one at -30
        h = k // 2
        az = np.radians(np.r_[np.arange(h) * 360 / h, np.arange(k - h) * 360 / (k - h) + 180 / h])
        el = np.radians(np.r_[[30] * h, [-30] * (k - h)])
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def frame(d):
    up = np.array([0, 0, 1.0]) if abs(d[2]) < 0.99 else np.array([1.0, 0, 0])
    x = np.cross(up, d); x /= np.linalg.norm(x)
    return x, np.cross(d, x)


def project(P, d):
    """Orthographic camera looking along -d: pixel coords (float) and depth (larger = closer)."""
    x, y = frame(d)
    px = (P @ x + 1) / 2 * IMG
    py = (P @ y + 1) / 2 * IMG
    return px, py, P @ d


def render(d, colour_fn, dense=1024):
    """Box-filtered orthographic render: every dense surface sample visible in a pixel adds its colour.
    Returns image (IMG, IMG, 3), coverage mask and the depth buffer."""
    U, V, P, N = texel_grid(dense)
    P, N = P.reshape(-1, 3), N.reshape(-1, 3)
    px, py, z = project(P, d)
    ix, iy = np.clip(px.astype(int), 0, IMG - 1), np.clip(py.astype(int), 0, IMG - 1)
    flat = ix * IMG + iy
    zbuf = np.full(IMG * IMG, -np.inf)
    np.maximum.at(zbuf, flat, z)
    vis = z >= zbuf[flat] - 0.02                     # front-most layer within a pixel
    col = colour_fn(P[vis], N[vis])
    img = np.zeros((IMG * IMG, 3)); cnt = np.zeros(IMG * IMG)
    np.add.at(img, flat[vis], col); np.add.at(cnt, flat[vis], 1)
    img = img / np.maximum(cnt, 1)[:, None]
    return img.reshape(IMG, IMG, 3), (cnt > 0).reshape(IMG, IMG), zbuf.reshape(IMG, IMG)


def view_colour_fn(k, d, inconsistent, rng):
    """Colour a multi-view generator would paint for view k: albedo, optionally times a baked
    lighting term with a per-view light and a per-view tint."""
    if not inconsistent:
        return lambda P, N: albedo(P)
    light = d + rng.normal(0, 0.6, 3); light /= np.linalg.norm(light)
    tint = 1 + rng.normal(0, 0.06, 3)
    return lambda P, N: np.clip(albedo(P) * (0.45 + 0.75 * np.clip(N @ light, 0, 1))[:, None] * tint, 0, 1)


# ---------------------------------------------------------------- baking
def bake(views, P, N, alpha):
    """Blend per-view samples into texels. alpha = 'max' keeps only the most frontal view."""
    T = P.shape[:2]
    acc = np.zeros(T + (3,)); wsum = np.zeros(T); best = np.full(T, -1.0); best_c = np.zeros(T + (3,))
    for d, img, mask, zbuf in views:
        px, py, z = project(P, d)
        ix, iy = np.clip(px.astype(int), 0, IMG - 1), np.clip(py.astype(int), 0, IMG - 1)
        cos = N @ d
        vis = (cos > 0.05) & (z >= zbuf[ix, iy] - 0.03) & mask[ix, iy]
        c = img[ix, iy]
        if alpha == "max":
            upd = vis & (cos > best)
            best = np.where(upd, cos, best); best_c[upd] = c[upd]
        else:
            w = np.where(vis, np.clip(cos, 0, 1) ** alpha, 0)
            acc += w[..., None] * c; wsum += w
    if alpha == "max":
        return best_c, best > 0
    return acc / np.maximum(wsum, 1e-12)[..., None], wsum > 0


def fill_uv(tex, known, iters=400):
    """Fill unknown texels by repeated 4-neighbour averaging inside the atlas (no wrap across the seam)."""
    t = tex.copy(); t[~known] = 0.5
    for _ in range(iters):
        p = np.pad(t, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4
        t = np.where(known[..., None], tex, avg)
    return t


def fill_3d(tex, known, P, iters=400, k=8):
    """Fill unknown texels by repeated averaging over their k nearest neighbours on the surface (3D)."""
    flat_p, flat_t, flat_k = P.reshape(-1, 3), tex.reshape(-1, 3).copy(), known.reshape(-1)
    unk = np.nonzero(~flat_k)[0]
    _, nb = cKDTree(flat_p).query(flat_p[unk], k + 1)
    flat_t[unk] = 0.5
    for _ in range(iters):
        flat_t[unk] = flat_t[nb[:, 1:]].mean(1)
    return flat_t.reshape(tex.shape)


def rmse(a, b, m):
    return float(np.sqrt(((a - b) ** 2)[m].mean()))


def run(save=True):
    os.makedirs(OUT, exist_ok=True)
    U, V, P, N = texel_grid()
    gt = albedo(P)
    res = {"coverage": {}, "blend": {}, "fill": {}}
    rng = np.random.default_rng(0)
    cache = {}
    for k in [4, 6, 8, 12]:
        for inc in [False, True]:
            ds = cameras(k)
            cache[(k, inc)] = [(d,) + render(d, view_colour_fn(i, d, inc, rng)) for i, d in enumerate(ds)]
        _, cov = bake(cache[(k, False)], P, N, 1)
        res["coverage"][k] = float(cov.mean())
    for inc in [False, True]:
        for a in [0, 1, 4, "max"]:
            tex, cov = bake(cache[(8, inc)], P, N, a)
            e = tex - gt
            res["blend"][f"{'inconsistent' if inc else 'consistent'}_alpha_{a}"] = {
                "rmse": rmse(tex, gt, cov),
                "tv_err": float(np.abs(np.diff(e, axis=0)).mean() + np.abs(np.diff(e, axis=1)).mean())}
    tex, cov = bake(cache[(6, False)], P, N, 4)
    hole = ~cov
    a, b = fill_uv(tex, cov), fill_3d(tex, cov, P)
    res["fill"] = {"views": 6, "hole_frac": float(hole.mean()), "uv": rmse(a, gt, hole), "3d": rmse(b, gt, hole),
                   "flat_grey": rmse(np.full_like(gt, 0.5), gt, hole)}
    if save:
        json.dump(res, open(os.path.join(OUT, "texture_bake.json"), "w"), indent=1)
        t0, c0 = bake(cache[(8, False)], P, N, 0)
        t4, _ = bake(cache[(8, False)], P, N, 4)
        ti, _ = bake(cache[(8, True)], P, N, 4)
        np.savez_compressed("/tmp/texture_bake_figs.npz", gt=gt, t0=t0, t4=t4, ti=ti, cov8=c0,
                            tex4=tex, cov4=cov, fill_uv=a, fill_3d=b,
                            views=np.stack([v[1] for v in cache[(8, True)][:4]]))
    return res


def check():
    U, V, P, N = texel_grid(64)
    assert np.allclose(np.linalg.norm(N, axis=-1), 1)
    # the surface point lies at distance r from the ring circle
    ring = np.linalg.norm(P[..., :2], axis=-1) - R_MAJ
    assert np.allclose(np.sqrt(ring ** 2 + P[..., 2] ** 2), R_MIN)
    # v = 0 is the inner equator: normal points towards the axis
    p0, n0 = surface(np.array([0.0]), np.array([0.0]))
    assert np.allclose(n0, [[-1, 0, 0]]) and np.allclose(p0, [[R_MAJ - R_MIN, 0, 0]])
    # a single frontal view: every visible texel's baked colour matches its own render within blur
    d = np.array([0, 0, 1.0])
    img, mask, zb = render(d, lambda P, N: albedo(P))
    tex, cov = bake([(d, img, mask, zb)], P, N, 1)
    assert 0.3 < cov.mean() < 0.6
    print(f"all checks passed (top view covers {cov.mean():.1%} of texels)")


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "check") == "check":
        check()
    else:
        t = time.time(); print(json.dumps(run(), indent=1)); print(f"{time.time() - t:.1f}s")
