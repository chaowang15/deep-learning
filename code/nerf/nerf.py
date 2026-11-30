"""A small NeRF (Mildenhall et al. 2020) that trains on a CPU in minutes.

Same pieces as the paper, scaled down: positional encoding, an MLP that outputs density and colour,
stratified sampling + volume rendering, hierarchical (coarse-to-fine) sampling with two networks.

    python nerf.py full            # PE + view directions + hierarchical sampling
    python nerf.py no_pe           # raw xyz input
    python nerf.py no_hier         # one network, uniform samples only (same number of network queries)
    python nerf.py no_viewdir      # colour does not depend on the viewing direction
Results go to ../../assets/nerf/results.json and checkpoints to ckpt/<name>.pt
"""
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "geom3d"))
from camera import pixel_rays  # noqa: E402

NEAR, FAR = 1.0, 4.4


def posenc(x, L):
    """gamma(x) = (x, sin(2^0 pi x), cos(2^0 pi x), ..., sin(2^(L-1) pi x), cos(2^(L-1) pi x))."""
    if L == 0:
        return x
    freqs = (2.0 ** torch.arange(L, dtype=x.dtype)) * math.pi       # (L,)
    xf = x[..., None, :] * freqs[:, None]                            # (..., L, 3)
    enc = torch.cat([torch.sin(xf), torch.cos(xf)], -1).flatten(-2)  # (..., 6L)
    return torch.cat([x, enc], -1)


class NeRF(nn.Module):
    """F(x, d) -> (sigma, rgb). Density depends on position only; colour also on direction."""

    def __init__(self, L_x=8, L_d=4, width=128, depth=4, use_viewdir=True):
        super().__init__()
        self.L_x, self.L_d, self.use_viewdir = L_x, L_d, use_viewdir
        dx = 3 + 6 * L_x
        layers = [nn.Linear(dx, width), nn.ReLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.ReLU()]
        self.trunk = nn.Sequential(*layers)
        self.sigma = nn.Linear(width, 1)
        self.feat = nn.Linear(width, width)
        dd = 3 + 6 * L_d if use_viewdir else 0
        self.rgb = nn.Sequential(nn.Linear(width + dd, width // 2), nn.ReLU(), nn.Linear(width // 2, 3))

    def forward(self, x, d):
        h = self.trunk(posenc(x, self.L_x))
        sigma = torch.relu(self.sigma(h)[..., 0])
        f = self.feat(h)
        if self.use_viewdir:
            f = torch.cat([f, posenc(d, self.L_d)], -1)
        return sigma, torch.sigmoid(self.rgb(f))


def stratified(n_rays, n, perturb=True):
    """n depths per ray in [NEAR, FAR]: one uniform sample inside each of n equal bins."""
    edges = torch.linspace(NEAR, FAR, n + 1)
    lo, hi = edges[:-1], edges[1:]
    u = torch.rand(n_rays, n) if perturb else torch.full((n_rays, n), 0.5)
    return lo + (hi - lo) * u


def volume_render(sigma, rgb, t, white_bkgd=True):
    """Discrete volume rendering. sigma (R, N), rgb (R, N, 3), t (R, N) sorted depths.
    Returns colour (R, 3), expected depth (R,), accumulated opacity (R,), weights (R, N)."""
    delta = torch.cat([t[:, 1:] - t[:, :-1], torch.full_like(t[:, :1], 1e10)], -1)
    alpha = 1 - torch.exp(-sigma * delta)                               # opacity of each segment
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha + 1e-10], -1), -1)[:, :-1]
    w = T * alpha                                                       # weights, sum <= 1
    acc = w.sum(-1)
    color = (w[..., None] * rgb).sum(-2)
    if white_bkgd:
        color = color + (1 - acc)[:, None]
    depth = (w * t).sum(-1) + (1 - acc) * FAR
    return color, depth, acc, w


def sample_pdf(t, w, n, perturb=True):
    """Inverse transform sampling: n new depths distributed like the piecewise-constant pdf given by
    weights w (R, N) on the bins between midpoints of t (R, N)."""
    mids = 0.5 * (t[:, 1:] + t[:, :-1])                                 # (R, N-1) bin edges
    w = w[:, 1:-1] + 1e-5                                               # (R, N-2) one per bin
    pdf = w / w.sum(-1, keepdim=True)
    cdf = torch.cat([torch.zeros_like(pdf[:, :1]), torch.cumsum(pdf, -1)], -1)   # (R, N-1)
    u = torch.rand(len(t), n) if perturb else torch.linspace(0, 1, n).expand(len(t), n)
    u = u.contiguous()
    idx = torch.searchsorted(cdf, u, right=True).clamp(1, cdf.shape[-1] - 1)
    c0, c1 = cdf.gather(-1, idx - 1), cdf.gather(-1, idx)
    b0, b1 = mids.gather(-1, idx - 1), mids.gather(-1, idx)
    frac = (u - c0) / (c1 - c0).clamp(min=1e-8)
    return b0 + frac * (b1 - b0)


CONFIGS = {
    "full": dict(pe=True, viewdir=True, hier=True),
    "no_pe": dict(pe=False, viewdir=True, hier=True),
    "no_hier": dict(pe=True, viewdir=True, hier=False),
    "no_viewdir": dict(pe=True, viewdir=False, hier=True),
}
N_C, N_F = 32, 64        # coarse samples, extra fine samples per ray


class Renderer(nn.Module):
    def __init__(self, pe=True, viewdir=True, hier=True):
        super().__init__()
        L = (8, 4) if pe else (0, 0)
        self.hier = hier
        self.coarse = NeRF(*L, use_viewdir=viewdir)
        self.fine = NeRF(*L, use_viewdir=viewdir) if hier else None

    def forward(self, o, d, perturb=True):
        R = len(o)
        if not self.hier:   # one network, all N_C + N_F samples stratified
            t = stratified(R, N_C + N_F, perturb)
            x = o[:, None] + t[..., None] * d[:, None]
            s, c = self.coarse(x, d[:, None].expand_as(x))
            return {"fine": volume_render(s, c, t)}
        t_c = stratified(R, N_C, perturb)
        x = o[:, None] + t_c[..., None] * d[:, None]
        s, c = self.coarse(x, d[:, None].expand_as(x))
        out_c = volume_render(s, c, t_c)
        t_f = sample_pdf(t_c, out_c[3].detach(), N_F, perturb)
        t, _ = torch.sort(torch.cat([t_c, t_f], -1), -1)
        x = o[:, None] + t[..., None] * d[:, None]
        s, c = self.fine(x, d[:, None].expand_as(x))
        return {"coarse": out_c, "fine": volume_render(s, c, t), "t_f": t_f}


def psnr(a, b):
    return (-10 * torch.log10(((a - b) ** 2).mean())).item()


@torch.no_grad()
def render_image(model, K, c2w, W, H, chunk=4096):
    o, d = pixel_rays(K, c2w, W, H)
    o, d = o.reshape(-1, 3).float(), d.reshape(-1, 3).float()
    cols, deps = [], []
    for i in range(0, len(o), chunk):
        out = model(o[i:i + chunk], d[i:i + chunk], perturb=False)["fine"]
        cols.append(out[0]); deps.append(out[1])
    return torch.cat(cols).reshape(H, W, 3).clamp(0, 1), torch.cat(deps).reshape(H, W)


def train(name, steps=4000, B=512, lr=5e-4, seed=0):
    torch.manual_seed(seed)
    data = torch.load("data/scene.pt")
    K, W, H = data["K"], data["W"], data["H"]
    tr = data["train"]
    rays = [pixel_rays(K, c, W, H) for c in tr["poses"]]
    O = torch.stack([r[0] for r in rays]).reshape(-1, 3).float()
    D = torch.stack([r[1] for r in rays]).reshape(-1, 3).float()
    C = tr["images"].reshape(-1, 3)
    model = Renderer(**CONFIGS[name])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 ** (s / steps))   # exponential decay to lr/10
    curve, t0 = [], time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(len(O), (B,))
        out = model(O[idx], D[idx])
        loss = ((out["fine"][0] - C[idx]) ** 2).mean()
        if "coarse" in out:
            loss = loss + ((out["coarse"][0] - C[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0:
            curve.append([step, psnr(out["fine"][0], C[idx]), round(time.time() - t0, 1)])
            if step % 1000 == 0:
                print(f"{name} step {step} train psnr {curve[-1][1]:.2f}  {curve[-1][2]:.0f}s", flush=True)
    te = data["test"]
    ps, renders = [], []
    for c2w, img in zip(te["poses"], te["images"]):
        rgb, dep = render_image(model, K, c2w, W, H)
        ps.append(psnr(rgb, img)); renders.append((rgb, dep))
    os.makedirs("ckpt", exist_ok=True)
    torch.save({"model": model.state_dict(), "config": CONFIGS[name], "renders": renders}, f"ckpt/{name}.pt")
    res = {"test_psnr": sum(ps) / len(ps), "test_psnr_each": ps, "curve": curve,
           "seconds": round(time.time() - t0), "params": sum(p.numel() for p in model.parameters())}
    print(f"{name}: test PSNR {res['test_psnr']:.2f} dB  ({res['seconds']} s)")
    return res


if __name__ == "__main__":
    torch.set_num_threads(4)
    names = sys.argv[1:] or list(CONFIGS)
    path = "../../assets/nerf/results.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for n in names:
        allres = json.load(open(path)) if os.path.exists(path) else {}
        allres[n] = train(n, steps=int(os.environ.get("STEPS", 4000)))
        json.dump(allres, open(path, "w"), indent=1)
