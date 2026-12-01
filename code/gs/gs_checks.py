"""Numerical checks for gs.py and the density control in train_gs.py (seconds, no training).

    python gs_checks.py      # -> ../../assets/3dgs/checks.json
"""
import json
import math
import os
import sys
import time

import torch

torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nerf"))
import gs                                                   # noqa: E402
from gs import covariance, project, radius, rasterize, render, rgb_to_sh, sh_basis, sh_to_rgb  # noqa
import nerf                                                 # noqa: E402
from camera import intrinsics, look_at                      # noqa: E402
from rotations import quat_to_matrix                        # noqa: E402
from train_gs import NAMES, DensityControl, GaussianAdam, PRESETS   # noqa: E402

torch.manual_seed(0)
out = {}
t_start = time.time()

# 1. the hand-computed pixel of the post: three Gaussians A, B, C, given unsorted
depth = torch.tensor([2.0, 1.5, 3.0])
opac = torch.tensor([0.8, 0.5, 0.9])
delta = torch.tensor([[1.0, 0.5], [2.0, 0.0], [0.0, 0.0]])              # pixel - mean
cov2 = torch.stack([torch.diag(torch.tensor(v)) for v in ([4.0, 1.0], [2.0, 2.0], [9.0, 9.0])])
rgb = torch.tensor([[0.9, 0.1, 0.1], [0.2, 0.4, 1.0], [0.1, 0.8, 0.2]])
ones3 = torch.ones(3)
img, acc = rasterize(torch.tensor([0.5, 0.5]) - delta, cov2, depth, rgb, opac,
                     torch.ones(3, dtype=torch.bool), 1, 1, ones3)
assert torch.allclose(img[0, 0], torch.tensor([0.5528, 0.3767, 0.3209]), atol=1e-4)
# same pixel through the NeRF post's volume_render: sigma_i delta_i = -ln(1 - alpha_i), delta = 1
alpha = (opac * torch.exp(-0.5 * (delta ** 2 / cov2.diagonal(dim1=1, dim2=2)).sum(1)))
o = torch.argsort(depth)
nerf.FAR = 4.0
c_nerf, _, acc_nerf, w_nerf = nerf.volume_render(-torch.log(1 - alpha[o])[None],
                                                 rgb[o][None], torch.tensor([[1.0, 2.0, 3.0]]))
out["example"] = {"alpha_sorted": alpha[o].tolist(), "weights": w_nerf[0].tolist(),
                  "color": img[0, 0].tolist(), "acc": acc.item(),
                  "vs_nerf": (c_nerf[0] - img[0, 0]).abs().max().item()}
assert (c_nerf[0] - img[0, 0]).abs().max() < 1e-6

# 2. Sigma = R S S^T R^T is symmetric PSD with eigenvalues s^2; q and 5q give the same Sigma
ls = torch.randn(1000, 3, dtype=torch.float64)
q = torch.randn(1000, 4, dtype=torch.float64)
S = covariance(ls, q)
ev = torch.linalg.eigvalsh(S)
out["covariance"] = {"asym": (S - S.transpose(1, 2)).abs().max().item(),
                     "min_eig": ev.min().item(),
                     "eig_vs_s2": (ev - torch.sort(torch.exp(2 * ls), -1).values).abs().max().item(),
                     "scale_q": (covariance(ls, 5 * q) - S).abs().max().item()}
assert out["covariance"]["min_eig"] > 0 and out["covariance"]["eig_vs_s2"] < 1e-10

# 3. an isotropic Gaussian on the optical axis: Sigma' = ((f s / z)^2 + 0.3) I
W = H = 100
K = intrinsics(W, H, 40.0)
c2w = look_at((2.0, -1.5, 1.2), (0.0, 0.0, 0.0))
w2c = torch.linalg.inv(c2w)
f = K[0, 0].item()
rows = []
for z, s in [(2.5, 0.05), (2.5, 0.005), (1.0, 0.1)]:
    mu = (c2w[:3, 3] + z * c2w[:3, 2])[None]                             # z along the view axis
    uv, c2, dep, _ = project(mu, covariance(torch.full((1, 3), math.log(s), dtype=torch.float64),
                                            torch.randn(1, 4, dtype=torch.float64)), K, w2c, W, H)
    var = (f * s / z) ** 2 + 0.3
    # the official code takes sqrt(max(0.1, mid^2 - det)), which is sqrt(0.1) for a circle
    r_true = math.ceil(3 * math.sqrt(var + math.sqrt(0.1)))
    rows.append({"z": z, "s": s, "var": var, "cov_err": (c2[0] - var * torch.eye(2, dtype=c2.dtype)).abs().max().item(),
                 "uv": uv[0].tolist(), "radius": radius(c2).item(), "radius_true": r_true,
                 "radius_3sigma": math.ceil(3 * math.sqrt(var))})
    assert rows[-1]["cov_err"] < 1e-9 and rows[-1]["radius"] == r_true
    assert torch.allclose(uv[0], torch.tensor([50.0, 50.0], dtype=torch.float64))
out["isotropic"] = rows

# 4. the local linearization (EWA): Monte Carlo projection of samples vs J W Sigma W^T J^T
rows = []
qa = torch.tensor([[0.9, 0.3, -0.2, 0.25]], dtype=torch.float64)
base = torch.log(torch.tensor([[1.0, 0.4, 0.2]], dtype=torch.float64))
mu = (c2w[:3, 3] + 2.0 * c2w[:3, 2] + 0.5 * c2w[:3, 0] - 0.3 * c2w[:3, 1])[None]   # off-axis
for scale in (0.02, 0.1, 0.3):
    Sig = covariance(base + math.log(scale), qa)
    _, c2, _, _ = project(mu, Sig, K, w2c, W, H, eps2d=0.0)
    L = torch.linalg.cholesky(Sig[0])
    X = mu + torch.randn(200_000, 3, dtype=torch.float64) @ L.T
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    uvs = Xc[:, :2] / Xc[:, 2:] * f + 50.0
    emp = torch.cov(uvs.T)
    rows.append({"scale": scale, "sigma_px": c2[0].diagonal().sqrt().tolist(),
                 "rel_err": ((emp - c2[0]).norm() / c2[0].norm()).item(),
                 "mean_shift_px": (uvs.mean(0) - project(mu, Sig, K, w2c, W, H)[0][0]).norm().item()})
out["ewa_vs_mc"] = rows
assert rows[0]["rel_err"] < 0.02 and rows[0]["rel_err"] < rows[-1]["rel_err"]

# 5. real SH basis is orthonormal on the sphere; a degree-0 colour does not depend on direction
d = torch.nn.functional.normalize(torch.randn(400_000, 3, dtype=torch.float64), dim=-1)
Y = sh_basis(d, 3)
gram = 4 * math.pi * (Y.T @ Y) / len(d)
c = torch.rand(5, 3, dtype=torch.float64)
c_back = sh_to_rgb(rgb_to_sh(c)[:, None], d[:5], 0)
out["sh"] = {"n_basis": Y.shape[1], "gram_max_err": (gram - torch.eye(16, dtype=gram.dtype)).abs().max().item(),
             "dc_roundtrip": (c_back - c).abs().max().item()}
assert out["sh"]["gram_max_err"] < 0.03 and out["sh"]["dc_roundtrip"] < 1e-12


# a tiny random scene in front of the camera, for the remaining checks
def tiny(n, dtype=torch.float64):
    g = torch.Generator().manual_seed(1)
    fwd, right, down = c2w[:3, 2], c2w[:3, 0], c2w[:3, 1]
    a = torch.rand(n, 3, generator=g, dtype=dtype)
    means = c2w[:3, 3] + (2.0 + a[:, :1]) * fwd + (a[:, 1:2] - 0.5) * 0.6 * right \
        + (a[:, 2:] - 0.5) * 0.6 * down
    return {"means": means, "log_scales": math.log(0.12) + 0.3 * torch.randn(n, 3, generator=g, dtype=dtype),
            "quats": torch.randn(n, 4, generator=g, dtype=dtype),
            "opacity_logit": torch.randn(n, generator=g, dtype=dtype),
            "sh": 0.3 * torch.randn(n, 16, 3, generator=g, dtype=dtype)}


Ks = intrinsics(8, 6, 40.0)
bg = torch.ones(3, dtype=torch.float64)

# 6. the input order of the Gaussians does not matter (they are sorted by depth inside)
gt = tiny(30)
perm = torch.randperm(30)
im1 = render(gt, Ks, c2w, 8, 6, 3, bg)["image"]
im2 = render({k: v[perm] for k, v in gt.items()}, Ks, c2w, 8, 6, 3, bg)["image"]
out["order"] = {"max_diff": (im1 - im2).abs().max().item()}
assert out["order"]["max_diff"] < 1e-12

# 7. autograd through the whole renderer vs finite differences (float64, clamps switched off)
g0 = {k: v.clone().requires_grad_(True) for k, v in tiny(4).items()}
keys = list(g0)


def f_render(*vals):
    r = render(dict(zip(keys, vals)), Ks, c2w, 8, 6, 3, bg, eps_alpha=0, max_alpha=None, t_min=0)
    return r["image"]


ok = torch.autograd.gradcheck(f_render, tuple(g0[k] for k in keys), eps=1e-6, atol=1e-5)
out["gradcheck"] = {"passed": bool(ok), "inputs": {k: list(v.shape) for k, v in g0.items()}}

# 8. the backward pass of the CUDA rasterizer: walk back to front, recover T_i = T_{i+1} / (1 - a_i)
n = 6
a = (torch.rand(n, dtype=torch.float64) * 0.8).requires_grad_(True)
col = torch.rand(n, 3, dtype=torch.float64).requires_grad_(True)
bgc = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
T = torch.cumprod(torch.cat([torch.ones(1, dtype=a.dtype), 1 - a[:-1]]), 0)
C = (T[:, None] * a[:, None] * col).sum(0) + torch.prod(1 - a) * bgc
dL_dC = torch.tensor([0.3, -1.2, 0.7], dtype=torch.float64)
ga, gc = torch.autograd.grad(C, [a, col], dL_dC)
with torch.no_grad():                          # only T_final is kept from the forward pass
    T_final, Tb, acc_c = torch.prod(1 - a), torch.prod(1 - a), torch.zeros(3, dtype=a.dtype)
    da, dc = torch.zeros(n, dtype=a.dtype), torch.zeros(n, 3, dtype=a.dtype)
    for i in reversed(range(n)):
        Tb = Tb / (1 - a[i])                                     # T_i
        dc[i] = a[i] * Tb * dL_dC                                # dC/dc_i = T_i a_i
        da[i] = (Tb * (col[i] - acc_c) - T_final / (1 - a[i]) * bgc) @ dL_dC
        acc_c = a[i] * col[i] + (1 - a[i]) * acc_c               # colour behind i, without bg
out["back_to_front"] = {"d_alpha_err": (da - ga).abs().max().item(),
                        "d_color_err": (dc - gc).abs().max().item()}
assert out["back_to_front"]["d_alpha_err"] < 1e-12 and out["back_to_front"]["d_color_err"] < 1e-12

# 9. tile keys: (tile id << 32) | depth bits; one sort orders by tile, then by depth
Wt, Ht, tile = 64, 48, 16
nt = torch.randint(0, (Wt // tile) * (Ht // tile), (5000,))
dz = torch.rand(5000) * 10 + 0.2
key = (nt.long() << 32) | dz.view(torch.int32).long()        # positive floats sort like their bits
o_key = torch.argsort(key)
o_lex = torch.argsort(nt.double() * 1e3 + dz.double())
out["tile_keys"] = {"same_order": bool((o_key == o_lex).all())}
assert out["tile_keys"]["same_order"]

# 10. density control: clone keeps the original, split replaces it by two with scales / 1.6
gd = {k: v.detach().float() for k, v in tiny(6).items()}
gd = {"means": gd["means"], "log_scales": gd["log_scales"], "quats": gd["quats"],
      "opacity_logit": gd["opacity_logit"].abs() + 1, "sh_dc": gd["sh"][:, :1], "sh_rest": gd["sh"][:, 1:]}
gd["log_scales"][:3] = math.log(0.01)                         # 3 small Gaussians
gd["log_scales"][3:] = math.log(0.5)                          # 3 large Gaussians
gd = {k: v.contiguous().requires_grad_(True) for k, v in gd.items()}
opt = GaussianAdam(gd, {k: 1e-3 for k in NAMES})
sum(v.sum() for v in gd.values()).backward(); opt.step()       # create Adam states
p = dict(PRESETS["gpu"])
dc_ = DensityControl(p, extent=3.0, n=6, device="cpu")
dc_.grad[:] = torch.tensor([1e-3, 0, 1e-3, 1e-3, 0, 0]); dc_.count[:] = 1
big_before = torch.exp(gd["log_scales"][3]).clone()
n_clone, n_split, n_drop = dc_.densify_and_prune(opt, prune_big=False)
st = opt.opt.state[gd["means"]]
out["densify"] = {"clone": n_clone, "split": n_split, "dropped": n_drop, "n_after": len(gd["means"]),
                  "split_scale_ratio": (big_before / torch.exp(gd["log_scales"][-1])).tolist(),
                  "adam_state_rows": len(st["exp_avg"])}
assert (n_clone, n_split, len(gd["means"])) == (2, 1, 6 + 2 + 2 - 1)
assert len(st["exp_avg"]) == len(gd["means"])
assert torch.allclose(big_before / torch.exp(gd["log_scales"][-1]), torch.full((3,), 1.6))

# 11. cost of the dense rasterizer: forward + backward, N Gaussians at 48 x 48 (CPU, 2 threads)
Kb = intrinsics(48, 48, 40.0)
gb = {k: v.float().requires_grad_(True) for k, v in tiny(1000).items()}
t0 = time.time()
rb = render(gb, Kb.float(), c2w.float(), 48, 48, 3, torch.ones(3))
rb["image"].sum().backward()
out["cost"] = {"N": 1000, "pixels": 48 * 48, "fwd_bwd_seconds": round(time.time() - t0, 3)}

out["total_seconds"] = round(time.time() - t_start, 2)
os.makedirs(os.path.join(HERE, "..", "..", "assets", "3dgs"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "..", "..", "assets", "3dgs", "checks.json"), "w"), indent=1)
for k, v in out.items():
    print(k, v)
print("all checks passed")
