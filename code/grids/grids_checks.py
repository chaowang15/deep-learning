"""Numerical checks for grids.py (about a second on a laptop CPU, no training).

    python grids_checks.py      # -> ../../assets/triplane/checks.json
"""
import json
import math
import os

import torch
import torch.nn.functional as F

from grids import (PRIMES, DenseGrid, GridField, HashGrid, OccupancyGrid, Triplane, VMGrid,
                   hash_params, n_params, sample_volume, trilinear)
from train import CONFIGS, Renderer, build_field

torch.set_num_threads(2)
torch.manual_seed(0)
os.chdir(os.path.dirname(os.path.abspath(__file__)))
out = {}

# 1. the hand-computed example in the post: one cell, w = (0.25, 0.5, 0.75)
V = torch.zeros(1, 2, 2, 2)                                   # [c, z, y, x]
for (i, j, k), v in {(0, 0, 0): 1, (1, 0, 0): 3, (0, 1, 0): 2, (1, 1, 0): 6,
                     (0, 0, 1): 0, (1, 0, 1): 4, (0, 1, 1): 5, (1, 1, 1): 8}.items():
    V[0, k, j, i] = v
x = torch.tensor([[-0.5, 0.0, 0.5]])                          # x = -1 + 2 w
out["example"] = {"trilinear": trilinear(V, x).item(), "grid_sample": sample_volume(V, x).item()}
assert abs(out["example"]["trilinear"] - 3.09375) < 1e-6
assert abs(out["example"]["grid_sample"] - 3.09375) < 1e-6

# 2. trilinear == grid_sample(align_corners=True); equals the stored value on vertices;
#    align_corners=False puts vertex i at -1 + (2i + 1) / R instead, so it does not
G = torch.randn(5, 7, 7, 7)
x = torch.rand(1000, 3) * 2 - 1
err = (trilinear(G, x) - sample_volume(G, x)).abs().max().item()
ijk = torch.randint(0, 7, (200, 3))
xv = -1 + 2 * ijk.float() / 6
on_vertex = (sample_volume(G, xv) - G[:, ijk[:, 2], ijk[:, 1], ijk[:, 0]].T).abs().max().item()
g = xv.view(1, -1, 1, 1, 3)
f_false = F.grid_sample(G[None], g, align_corners=False).view(5, -1).T
xv_false = -1 + (2 * ijk.float() + 1) / 7
f_false_ok = F.grid_sample(G[None], xv_false.view(1, -1, 1, 1, 3), align_corners=False).view(5, -1).T
out["grid_sample"] = {
    "trilinear_vs_grid_sample": err, "on_vertex_err": on_vertex,
    "align_false_same_coords_err": (f_false - G[:, ijk[:, 2], ijk[:, 1], ijk[:, 0]].T).abs().max().item(),
    "align_false_shifted_coords_err":
        (f_false_ok - G[:, ijk[:, 2], ijk[:, 1], ijk[:, 0]].T).abs().max().item()}
assert err < 1e-5 and on_vertex < 1e-5
assert out["grid_sample"]["align_false_same_coords_err"] > 0.1
assert out["grid_sample"]["align_false_shifted_coords_err"] < 1e-5

# 3. trilinear interpolation reproduces affine functions exactly (and is only C^0 in general)
r = torch.linspace(-1, 1, 9)
zz, yy, xx = torch.meshgrid(r, r, r, indexing="ij")
A = (0.3 * xx - 1.2 * yy + 2.0 * zz + 0.5)[None]
x = torch.rand(500, 3) * 2 - 1
affine_err = (sample_volume(A, x)[:, 0] - (x @ torch.tensor([0.3, -1.2, 2.0]) + 0.5)).abs().max()
out["affine_err"] = affine_err.item()
assert affine_err < 1e-5

# 4. hash encoding: index ranges, dense levels are 1:1, int64 math == CUDA's uint32 math,
#    and one point touches at most 2^d entries per level
h = HashGrid(L=16, F=2, log2_T=19, n_min=16, n_max=2048)
levels = []
for l, n in enumerate(h.res):
    ijk = torch.randint(0, n + 1, (20000, 3))
    idx = h.index(ijk, l)
    assert idx.min() >= 0 and idx.max() < len(h.tables[l])
    if h.dense[l]:
        r = torch.arange(n + 1)
        allv = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).view(-1, 3)
        assert h.index(allv, l).unique().numel() == (n + 1) ** 3
    else:
        m32 = 0xFFFFFFFF
        h32 = ((ijk[:, 0] * PRIMES[0]) & m32) ^ ((ijk[:, 1] * PRIMES[1]) & m32) \
            ^ ((ijk[:, 2] * PRIMES[2]) & m32)
        assert torch.equal(h32 & (h.T - 1), idx)
    levels.append([n, bool(h.dense[l]), len(h.tables[l])])
out["hash_levels"] = {"b": h.b, "levels": levels}
n = h.res[-1]
ijk = torch.randint(0, n + 1, (h.T, 3))                        # T random vertices of the finest level
used = h.index(ijk, len(h.res) - 1).unique().numel()
out["hash_fill"] = {"vertices": h.T, "distinct_entries": used, "expected": h.T * (1 - math.exp(-1))}
x = torch.rand(1, 3) * 2 - 1
h(x).sum().backward()
touched = [int((t.grad.abs().sum(-1) > 0).sum()) for t in h.tables]
out["hash_grad_rows_per_level"] = touched
assert max(touched) <= 8

# 5. parameter counts: the table in the background section and the experiment's budgets
nerf_mlp = n_params(build_field(CONFIGS["mlp"]))
counts = {
    "dense_256_C16": 256 ** 3 * 16, "dense_512_plenoxels_28": 512 ** 3 * 28,
    "triplane_256_C32": n_params(Triplane(256, 32)),
    "hash_L16_T19_bound": 16 * 2 ** 19 * 2, "hash_L16_T19_actual": n_params(h),
    "nerf_mlp": nerf_mlp,
}
assert counts["triplane_256_C32"] == 3 * 256 ** 2 * 32
assert counts["hash_L16_T19_actual"] == hash_params(16, 2, 19, 16, 2048)
budgets = {}
for name, cfg in CONFIGS.items():
    f = build_field(cfg)
    enc = n_params(f.enc) if hasattr(f, "enc") else 0
    budgets[name] = {"total": n_params(f), "encoding": enc, "decoder": n_params(f) - enc}
    if cfg["kind"] == "voxel":
        assert enc == cfg["res"] ** 3 * cfg["C"]
    if cfg["kind"] == "triplane":
        assert enc == 3 * cfg["res"] ** 2 * cfg["C"]
    if cfg["kind"] == "hash":
        assert enc == hash_params(cfg["L"], cfg["F"], cfg["log2_T"], cfg["n_min"], cfg["n_max"])
vm = VMGrid(300, 16)
assert n_params(vm) == 3 * 16 * (300 ** 2 + 300)
counts["vm_300_R16"] = n_params(vm)
out["params"], out["budgets"] = counts, budgets

# 6. triplane: each plane sees the right pair of coordinates (grid_sample reads (x, y) as (W, H))
R = 17
tp = Triplane(R, 2)
r = torch.linspace(-1, 1, R)
vv, uu = torch.meshgrid(r, r, indexing="ij")                   # plane tensor is [c, v, u]
with torch.no_grad():
    tp.planes.copy_(torch.stack([torch.stack([uu, vv])] * 3))  # channel 0 = width coord, 1 = height
x = torch.rand(300, 3) * 2 - 1
f = tp.sample(x)                                               # (3, P, 2)
proj_err = max((f[p] - x[:, [a, b]]).abs().max().item() for p, (a, b) in enumerate(Triplane.PLANES))
out["triplane_projection_err"] = proj_err
assert proj_err < 1e-5

# 7. a triplane (sum) is a VM factorization whose vector factors are all 1
vm = VMGrid(R, 4)
tp = Triplane(R, 4, "sum")
with torch.no_grad():
    vm.mats.copy_(torch.randn_like(vm.mats)); vm.vecs.fill_(1.0); tp.planes.copy_(vm.mats)
v_out = vm(x).view(len(x), 3, 4).sum(1)
out["vm_ones_vs_triplane"] = (v_out - tp(x)).abs().max().item()
assert out["vm_ones_vs_triplane"] < 1e-5

# 8. ghosts: three points light up a fourth one in a triplane, with products and with sums
R = 5                                                          # vertices at -1, -0.5, 0, 0.5, 1
a, b, c, a2, b2, c2 = 1, 2, 3, 3, 1, 1                         # vertex indices
pts = [(a, b, c2), (a, b2, c), (a2, b, c)]
ghost = (a, b, c)
fuse = {}
for mode in ("prod", "sum"):
    tp = Triplane(R, 1, mode)
    with torch.no_grad():
        tp.planes.zero_()
        for p in pts:
            for k, (u, v) in enumerate(Triplane.PLANES):
                tp.planes[k, 0, p[v], p[u]] = 1.0
    r = torch.arange(R)
    allv = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).view(-1, 3)
    val = tp(-1 + 2 * allv.float() / (R - 1))[:, 0]
    top = val.max().item()
    lit = [tuple(v.tolist()) for v in allv[val > top - 1e-6]]
    fuse[mode] = {"max": top, "n_at_max": len(lit), "ghost_at_max": ghost in lit,
                  "n_with_value_2": int(((val - 2).abs() < 1e-6).sum())}
out["ghost"] = fuse
assert fuse["prod"]["n_at_max"] == 4 and fuse["prod"]["ghost_at_max"]

# 9. low rank likes axis-aligned shapes: numerical rank of a square image, aligned vs rotated 45°
S = 64
r = (torch.arange(S) + 0.5) / S * 2 - 1
yy, xx = torch.meshgrid(r, r, indexing="ij")
ranks = {}
for name, img in {"aligned": (xx.abs() < 0.5) & (yy.abs() < 0.5),
                  "rotated_45": (xx.abs() + yy.abs()) < 0.5 * math.sqrt(2)}.items():
    s = torch.linalg.svdvals(img.double())
    ranks[name] = {"rank_1pct": int((s > 0.01 * s[0]).sum()), "rank_exact": int((s > 1e-9).sum())}
out["rank"] = ranks
assert ranks["aligned"]["rank_exact"] == 1

# 10. occupancy grid: a field with density in one cell marks exactly that cell
cell = torch.tensor([10, 6, 12])                               # (i, j, k) of a 16^3 grid


def one_cell(x, d):
    return ((x + 1) / 2 * 16).floor().long().eq(cell).all(-1).float() * 50, None


og = OccupancyGrid(res=16, thresh=1.0)
og.update(one_cell, 16)
p_in = (-1 + (cell + 0.3) * 2 / 16)[None]
p_out = (-1 + (cell + torch.tensor([1.3, 0.3, 0.3])) * 2 / 16)[None]
out["occupancy"] = {"occupied_cells": int(og.bits.sum()), "in": bool(og(p_in)[0]),
                    "neighbour": bool(og(p_out)[0])}
assert og.bits.sum() == 1 and og(p_in)[0] and not og(p_out)[0]

# 11. every experiment setting builds and renders 4 rays (one forward pass, no training)
o = torch.zeros(4, 3) + torch.tensor([0.0, -2.7, 0.3])
d = F.normalize(torch.tensor([0.0, 1.0, -0.1]) + 0.05 * torch.randn(4, 3), dim=-1)
shapes = {}
for name, cfg in CONFIGS.items():
    model = Renderer(build_field(cfg))
    col, dep, acc, w = model(o, d, perturb=False)["fine"]
    assert col.shape == (4, 3) and w.shape == (4, 256) and (acc <= 1 + 1e-6).all()
    shapes[name] = list(col.shape)
out["render_shapes"] = shapes

os.makedirs("../../assets/triplane", exist_ok=True)
json.dump(out, open("../../assets/triplane/checks.json", "w"), indent=1)
for k, v in out.items():
    print(k, v)
print("all checks passed")
