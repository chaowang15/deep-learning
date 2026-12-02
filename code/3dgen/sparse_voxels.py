"""How many voxels does a surface occupy? Coarse-to-fine sparse voxelization in NumPy.

Companion code for the post "稀疏体素路线" (3D generation series, post 4). CPU only, ~20 s.

    python sparse_voxels.py check    # small consistency checks, < 5 s
    python sparse_voxels.py run      # -> assets/3dgen-sparse/sparse_voxels.json
    python sparse_voxels_figs.py     # figures

A voxel of size h is "active" if the surface passes within its circumscribed sphere, i.e. if the
(unsigned) distance from the voxel centre to the surface is <= sqrt(3)/2 * h. Starting from a 16^3
grid, only the 8 children of active voxels are tested at the next level (2x finer), the same
coarse-to-fine pruning sparse-voxel decoders use. Works for closed and open surfaces alike because it
only needs an unsigned distance.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "assets", "3dgen-sparse")
CHILD = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])   # 8 child offsets


# ---------------------------------------------------------------- unsigned distances of a few surfaces
def d_sphere(p, r=0.8):
    return np.abs(np.linalg.norm(p, axis=-1) - r)


def d_torus(p, R=0.55, r=0.2):
    q = np.stack([np.linalg.norm(p[..., :2], axis=-1) - R, p[..., 2]], -1)
    return np.abs(np.linalg.norm(q, axis=-1) - r)


def d_plate(p, a=0.6):
    """An open square sheet z = 0, |x|, |y| <= a (a 'leaf' or a piece of cloth)."""
    q = np.maximum(np.abs(p[..., :2]) - a, 0)
    return np.sqrt((q ** 2).sum(-1) + p[..., 2] ** 2)


_BEADS = np.random.default_rng(7).uniform(-0.75, 0.75, (150, 3))


def d_beads(p, r=0.03):
    """150 small spheres of radius 0.03 (many small parts: screws, beads, hair strands)."""
    flat = p.reshape(-1, 3)
    out = np.empty(len(flat))
    for a in range(0, len(flat), 20000):                 # chunks keep the (chunk, 150) array small
        q = flat[a:a + 20000]
        out[a:a + 20000] = np.abs(np.sqrt(((q[:, None] - _BEADS[None]) ** 2).sum(-1)) - r).min(1)
    return out.reshape(p.shape[:-1])


SHAPES = {"sphere": d_sphere, "torus": d_torus, "plate": d_plate, "beads": d_beads}
AREA = {"sphere": 4 * np.pi * 0.8 ** 2, "torus": 4 * np.pi ** 2 * 0.55 * 0.2, "plate": 1.2 ** 2,
        "beads": 150 * 4 * np.pi * 0.03 ** 2}            # beads may overlap a little; upper bound


def centres(idx, n):
    h = 2.0 / n
    return -1 + (idx + 0.5) * h


def coarse_to_fine(dist, n0=16, n_max=1024):
    """Active voxel indices at every level n0, 2 n0, ..., n_max, refining only children of active voxels."""
    g = np.arange(n0)
    idx = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    n, levels = n0, {}
    while True:
        h = 2.0 / n
        act = idx[dist(centres(idx, n)) <= np.sqrt(3) / 2 * h]
        levels[n] = {"active": act, "tested": len(idx)}
        if n == n_max:
            return levels
        idx = (act[:, None, :] * 2 + CHILD[None]).reshape(-1, 3)   # 8 children of each active voxel
        n *= 2


def dense_active(dist, n):
    g = np.arange(n)
    idx = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    return idx[dist(centres(idx, n)) <= np.sqrt(3) / 2 * (2.0 / n)]


def space_to_channel(idx, feat):
    """Pack the (up to) 8 children of each parent into one token with 8*C channels (missing children = 0).
    Returns parent indices (P, 3) and packed features (P, 8*C)."""
    parent = idx // 2
    child = (idx % 2) @ np.array([4, 2, 1])                          # 0..7
    uniq, inv = np.unique(parent, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    C = feat.shape[1]
    packed = np.zeros((len(uniq), 8, C))
    packed[inv, child] = feat
    return uniq, packed.reshape(len(uniq), 8 * C)


def channel_to_space(parent, packed, C):
    """Inverse of space_to_channel; returns only children whose packed slot is non-zero."""
    p = packed.reshape(len(parent), 8, C)
    keep = np.abs(p).sum(-1) > 0
    pi, ci = np.nonzero(keep)
    idx = parent[pi] * 2 + CHILD[ci]
    return idx, p[pi, ci]


def run():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for name, dist in SHAPES.items():
        t0 = time.time()
        lv = coarse_to_fine(dist)
        rows = []
        for n, v in lv.items():
            a = len(v["active"])
            rows.append({"n": n, "active": a, "tested": v["tested"], "dense": n ** 3,
                         "frac_of_dense": a / n ** 3,
                         "child_frac": None if n == 16 else a / v["tested"]})
        res[name] = {"levels": rows, "sec": time.time() - t0}
        print(name, [(r["n"], r["active"]) for r in rows], f"{time.time() - t0:.1f}s")
    # slopes of log(active) vs log(n) between 256 and 1024
    for name in res:
        r = {x["n"]: x["active"] for x in res[name]["levels"]}
        res[name]["slope_256_1024"] = float(np.log(r[1024] / r[256]) / np.log(4))
    # token counts under the two papers' compressions
    res["tokens"] = {name: {
        "trellis_64_active": next(x["active"] for x in res[name]["levels"] if x["n"] == 64),
        "trellis2_1024_f16": next(x["active"] for x in res[name]["levels"] if x["n"] == 64),
        "trellis2_512_f16": next(x["active"] for x in res[name]["levels"] if x["n"] == 32),
        "voxels_1024": next(x["active"] for x in res[name]["levels"] if x["n"] == 1024),
    } for name in SHAPES}
    json.dump(res, open(os.path.join(OUT, "sparse_voxels.json"), "w"), indent=1)


def check():
    # coarse-to-fine finds exactly the dense result (the activity test is conservative and nested)
    for name, dist in SHAPES.items():
        lv = coarse_to_fine(dist, n_max=64)
        a = {tuple(x) for x in lv[64]["active"]}
        b = {tuple(x) for x in dense_active(dist, 64)}
        assert a == b, (name, len(a), len(b))
    # space-to-channel is lossless
    rng = np.random.default_rng(0)
    idx = coarse_to_fine(d_torus, n_max=64)[64]["active"]
    feat = rng.normal(size=(len(idx), 4))
    par, packed = space_to_channel(idx, feat)
    idx2, feat2 = channel_to_space(par, packed, 4)
    o1, o2 = np.lexsort(idx.T), np.lexsort(idx2.T)
    assert np.array_equal(idx[o1], idx2[o2]) and np.allclose(feat[o1], feat2[o2])
    assert packed.shape == (len(par), 32) and len(par) < len(idx)
    print(f"all checks passed (torus 64^3: {len(idx)} voxels -> {len(par)} tokens after 2x2x2 packing)")


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
