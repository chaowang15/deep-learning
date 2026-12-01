"""Numerical checks for the volume rendering and sampling code in nerf.py (a few seconds, no training).

    python nerf_checks.py      # -> ../../assets/nerf/checks.json
"""
import json
import math
import os

import torch

import nerf
from nerf import CONFIGS, PRESETS, build, posenc, sample_pdf, stratified, volume_render

torch.set_num_threads(2)
torch.manual_seed(0)
os.chdir(os.path.dirname(os.path.abspath(__file__)))
out = {}

# 1. the hand-computed example in the post: 4 samples, delta = 0.5, far = 3.0
nerf.FAR = 3.0
t = torch.tensor([[1.0, 1.5, 2.0, 2.5]])
sigma = torch.tensor([[0.0, 1.0, 4.0, 2.0]])
rgb = torch.tensor([[[1.0, 1.0, 1.0], [0.2, 0.4, 1.0], [0.9, 0.1, 0.1], [0.1, 0.8, 0.2]]])
color, depth, acc, w = volume_render(sigma, rgb, t)
out["example"] = {"w": w[0].tolist(), "acc": acc.item(), "color": color[0].tolist(), "depth": depth.item()}
assert torch.allclose(w[0], torch.tensor([0.0, 0.3935, 0.5245, 0.0519]), atol=1e-4)

# 2. constant density: transmittance and opacity have closed forms, for any sample positions
nerf.FAR = 4.4
s0, L = 0.7, nerf.FAR - nerf.NEAR
for n in (4, 64):
    t = stratified(1000, n)                                   # random, uneven spacing
    t[:, 0] = nerf.NEAR                                       # integrate from the near plane
    sig = torch.full_like(t, s0)
    _, dep, acc, w = volume_render(sig, torch.zeros(*t.shape, 3), t)
    T = 1 - (torch.cumsum(w, -1) - w)                         # T_i = 1 - sum_{j<i} w_j
    err_T = (T - torch.exp(-s0 * (t - nerf.NEAR))).abs().max().item()
    err_acc = (acc - (1 - math.exp(-s0 * L))).abs().max().item()
    dep_true = nerf.NEAR + (1 - math.exp(-s0 * L)) / s0       # E[t] with the far plane as background
    out[f"const_density_n{n}"] = {"T_err": err_T, "acc_err": err_acc,
                                  "depth_err": (dep - dep_true).abs().mean().item()}
    assert err_T < 1e-5 and err_acc < 1e-5

# 3. weights are non-negative and sum to 1 - T_{N+1} <= 1; same as front-to-back "over" compositing
t, _ = torch.sort(stratified(500, 32), -1)
sig = torch.rand(500, 32) * 5 * (torch.rand(500, 32) < 0.3)
rgb = torch.rand(500, 32, 3)
color, _, acc, w = volume_render(sig, rgb, t, white_bkgd=False)
alpha = 1 - torch.exp(-sig * torch.diff(t, dim=-1, append=torch.full_like(t[:, :1], nerf.FAR)))
c_over, T = torch.zeros(500, 3), torch.ones(500)
for i in range(32):                                           # C += T alpha_i c_i; T *= 1 - alpha_i
    c_over += (T * alpha[:, i])[:, None] * rgb[:, i]
    T = T * (1 - alpha[:, i])
out["weights"] = {"min": w.min().item(), "max_sum": acc.max().item(),
                  "sum_vs_1_minus_T": (acc - (1 - T)).abs().max().item(),
                  "over_vs_render": (c_over - color).abs().max().item()}
assert w.min() >= 0 and acc.max() <= 1 + 1e-6 and (c_over - color).abs().max() < 1e-5

# 4. inverse transform sampling reproduces the piecewise-constant pdf
tc = torch.linspace(0, 1, 11)[None]                           # mids: 0.05, 0.15, ..., 0.95
wc = torch.tensor([[0, 0, 1, 1, 6, 1, 0, 0, 1, 0, 0]], dtype=torch.float)   # w[1:-1] used
s = sample_pdf(tc, wc, 200_000)[0]
mids = 0.5 * (tc[0, 1:] + tc[0, :-1])
hist = torch.histc(s, bins=9, min=mids[0].item(), max=mids[-1].item()) / len(s)
p = (wc[0, 1:-1] + 1e-5) / (wc[0, 1:-1] + 1e-5).sum()
out["inverse_cdf"] = {"hist": [round(v, 4) for v in hist.tolist()], "pdf": [round(v, 4) for v in p.tolist()],
                      "max_diff": (hist - p).abs().max().item()}
assert (hist - p).abs().max() < 0.005

# 5. stratified samples stay in their bins; positional encoding shape and range
t = stratified(100, 8)
edges = torch.linspace(nerf.NEAR, nerf.FAR, 9)
assert ((t >= edges[:-1]) & (t <= edges[1:])).all()
g = posenc(torch.rand(5, 3) * 2 - 1, 10)
assert g.shape == (5, 63) and g[:, 3:].abs().max() <= 1

# 6. every setting builds and renders 4 rays with the right shapes (one forward pass, no training)
out["params"] = {"paper_one_network": sum(p.numel() for p in nerf.NeRF().parameters())}
o, d = torch.zeros(4, 3), torch.nn.functional.normalize(torch.randn(4, 3), dim=-1)
for preset in PRESETS:
    for c in CONFIGS:
        m = build(c, preset)
        col, dep, acc, w = m(o, d)["fine"]
        n = PRESETS[preset]["n_c"] * 2 + PRESETS[preset]["n_f"] if c == "no_hier" else \
            PRESETS[preset]["n_c"] + PRESETS[preset]["n_f"]
        assert col.shape == (4, 3) and dep.shape == acc.shape == (4,) and w.shape == (4, n)
        out["params"][f"{preset}/{c}"] = sum(p.numel() for p in m.parameters())

json.dump(out, open("../../assets/nerf/checks.json", "w"), indent=1)
for k, v in out.items():
    print(k, {a: (round(b, 6) if isinstance(b, float) else b) for a, b in v.items()})
print("all checks passed")
