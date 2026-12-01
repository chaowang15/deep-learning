"""A small NeRF (Mildenhall et al. 2020) on a synthetic scene.

Same pieces as the paper: positional encoding, an MLP with a skip connection that outputs density
and colour, stratified sampling + volume rendering, hierarchical (coarse-to-fine) sampling with two
networks. Four settings for the ablation:

    full        PE + view directions + hierarchical sampling
    no_pe       raw xyz (and raw d) as input
    no_hier     one network, stratified samples only, as many queries per ray as full
    no_viewdir  colour does not depend on the viewing direction

Two presets (see PRESETS): "gpu" is the experiment in the post, "cpu" a scaled-down smoke run.

    python scene.py --res 100 --n-train 100                        # once, a few seconds
    python nerf.py all --preset gpu --device cuda                  # or: full no_pe ...
    python scene.py --res 48 --n-train 60 && python nerf.py full --preset cpu --steps 300

Results: ../../assets/nerf/<config>.json; checkpoints with the test renders: ckpt/<config>.pt.
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "geom3d"))
from camera import pixel_rays  # noqa: E402

NEAR, FAR = 1.0, 4.4          # depth range of every ray, in scene units


def posenc(x, L):
    """gamma(x) = (x, sin(2^0 pi x), cos(2^0 pi x), ..., sin(2^(L-1) pi x), cos(2^(L-1) pi x)).
    x (..., 3) -> (..., 3 + 6L). The paper's formula has no x; its code (and ours) keeps it."""
    if L == 0:
        return x
    freqs = (2.0 ** torch.arange(L, dtype=x.dtype, device=x.device)) * math.pi   # (L,)
    xf = x[..., None, :] * freqs[:, None]                            # (..., L, 3)
    enc = torch.cat([torch.sin(xf), torch.cos(xf)], -1).flatten(-2)  # (..., 6L)
    return torch.cat([x, enc], -1)


class NeRF(nn.Module):
    """F(x, d) -> (sigma, rgb). Density depends on position only; colour also on direction.
    Paper: L_x=10, L_d=4, depth=8, width=256, skip=5 (gamma(x) is concatenated to the output
    of the 5th layer, i.e. to the input of layer index 5)."""

    def __init__(self, L_x=10, L_d=4, depth=8, width=256, skip=5, use_viewdir=True):
        super().__init__()
        self.L_x, self.L_d, self.skip, self.use_viewdir = L_x, L_d, skip, use_viewdir
        dx, dd = 3 + 6 * L_x, 3 + 6 * L_d
        self.layers = nn.ModuleList([nn.Linear(dx, width)] + [
            nn.Linear(width + (dx if i == skip else 0), width) for i in range(1, depth)])
        self.sigma = nn.Linear(width, 1)
        self.feat = nn.Linear(width, width)
        self.rgb = nn.Sequential(nn.Linear(width + (dd if use_viewdir else 0), width // 2),
                                 nn.ReLU(), nn.Linear(width // 2, 3))

    def forward(self, x, d):
        gx = posenc(x, self.L_x)
        h = gx
        for i, layer in enumerate(self.layers):
            if i == self.skip:
                h = torch.cat([h, gx], -1)
            h = torch.relu(layer(h))
        sigma = torch.relu(self.sigma(h)[..., 0])                   # density >= 0
        f = self.feat(h)
        if self.use_viewdir:
            f = torch.cat([f, posenc(d, self.L_d)], -1)
        return sigma, torch.sigmoid(self.rgb(f))                    # colour in (0, 1)


def stratified(n_rays, n, perturb=True, device="cpu"):
    """n depths per ray in [NEAR, FAR]: one uniform sample inside each of n equal bins."""
    edges = torch.linspace(NEAR, FAR, n + 1, device=device)
    lo, hi = edges[:-1], edges[1:]
    u = (torch.rand(n_rays, n, device=device) if perturb
         else torch.full((n_rays, n), 0.5, device=device))
    return lo + (hi - lo) * u


def volume_render(sigma, rgb, t, white_bkgd=True):
    """Discrete volume rendering. sigma (R, N), rgb (R, N, 3), t (R, N) sorted depths.
    Segment i is [t_i, t_{i+1}]; the last one ends at FAR.
    Returns colour (R, 3), expected depth (R,), accumulated opacity (R,), weights (R, N)."""
    delta = torch.diff(t, dim=-1, append=torch.full_like(t[:, :1], FAR))
    tau = sigma * delta                                     # optical depth of each segment
    alpha = 1 - torch.exp(-tau)                             # opacity of each segment
    T = torch.exp(-(torch.cumsum(tau, -1) - tau))           # transmittance: exp(-sum_{j<i} tau_j)
    w = T * alpha                                           # weights, sum <= 1
    acc = w.sum(-1)
    color = (w[..., None] * rgb).sum(-2)
    if white_bkgd:                                          # what is not absorbed sees white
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
    u = (torch.rand(len(t), n, device=t.device) if perturb
         else torch.linspace(0, 1, n, device=t.device).expand(len(t), n))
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
PRESETS = {   # gpu = the paper's network and samples; cpu = a smoke run that finishes in minutes
    "gpu": dict(net=dict(depth=8, width=256, skip=5), L=(10, 4), n_c=64, n_f=128,
                batch=2048, steps=20000, lr=5e-4),
    "cpu": dict(net=dict(depth=4, width=128, skip=2), L=(8, 4), n_c=32, n_f=64,
                batch=512, steps=3000, lr=2e-3),
}


class Renderer(nn.Module):
    def __init__(self, pe=True, viewdir=True, hier=True, net=None,
                 L=(10, 4), n_c=64, n_f=128):
        super().__init__()
        net = net or {}
        L = L if pe else (0, 0)
        self.hier, self.n_c, self.n_f = hier, n_c, n_f
        self.coarse = NeRF(*L, use_viewdir=viewdir, **net)
        self.fine = NeRF(*L, use_viewdir=viewdir, **net) if hier else None

    def query(self, net, o, d, t):
        x = o[:, None] + t[..., None] * d[:, None]            # (R, N, 3) points on the rays
        return net(x, d[:, None].expand_as(x))

    def forward(self, o, d, perturb=True):
        R = len(o)
        if not self.hier:   # one network; as many queries as coarse + fine: 2 N_c + N_f
            t = stratified(R, 2 * self.n_c + self.n_f, perturb, o.device)
            return {"fine": volume_render(*self.query(self.coarse, o, d, t), t)}
        t_c = stratified(R, self.n_c, perturb, o.device)
        out_c = volume_render(*self.query(self.coarse, o, d, t_c), t_c)
        t_f = sample_pdf(t_c, out_c[3].detach(), self.n_f, perturb)   # no gradient into t_f
        t, _ = torch.sort(torch.cat([t_c, t_f], -1), -1)
        out_f = volume_render(*self.query(self.fine, o, d, t), t)
        return {"coarse": out_c, "fine": out_f}


def build(config, preset):
    p = PRESETS[preset]
    return Renderer(**CONFIGS[config], net=p["net"], L=p["L"], n_c=p["n_c"], n_f=p["n_f"])


def psnr(a, b):
    return (-10 * torch.log10(((a - b) ** 2).mean())).item()


@torch.no_grad()
def render_image(model, K, c2w, W, H, chunk=8192):
    dev = next(model.parameters()).device
    o, d = pixel_rays(K, c2w, W, H)                         # float64 on the CPU, then cast
    o, d = o.reshape(-1, 3).float().to(dev), d.reshape(-1, 3).float().to(dev)
    cols, deps, accs = [], [], []
    for i in range(0, len(o), chunk):
        c, dep, acc, _ = model(o[i:i + chunk], d[i:i + chunk], perturb=False)["fine"]
        cols.append(c); deps.append(dep); accs.append(acc)
    shape = (H, W)
    return (torch.cat(cols).reshape(*shape, 3).clamp(0, 1).cpu(),
            torch.cat(deps).reshape(shape).cpu(), torch.cat(accs).reshape(shape).cpu())


def evaluate(model, data, views=None):
    """Test PSNR, and depth error (mean |depth - true depth|) on pixels that hit an object."""
    te, K, W, H = data["test"], data["K"], data["W"], data["H"]
    views = range(len(te["poses"])) if views is None else views
    ps, derr, renders = [], [], []
    for i in views:
        rgb, dep, acc = render_image(model, K, te["poses"][i], W, H)
        gt_d = te["depths"][i]
        hit = torch.isfinite(gt_d)
        ps.append(psnr(rgb, te["images"][i]))
        derr.append((dep - gt_d)[hit].abs().mean().item())
        renders.append((rgb, dep, acc))
    return ps, derr, renders


def train(config, preset="gpu", steps=None, device="cpu", seed=0, eval_every=None):
    p = PRESETS[preset]
    steps, B, lr = steps or p["steps"], p["batch"], p["lr"]
    eval_every = eval_every or max(steps // 20, 1)
    torch.manual_seed(seed)
    data = torch.load("data/scene.pt")
    K, W, H, tr = data["K"], data["W"], data["H"], data["train"]
    rays = [pixel_rays(K, c, W, H) for c in tr["poses"]]
    O = torch.stack([r[0] for r in rays]).reshape(-1, 3).float().to(device)   # all training rays
    D = torch.stack([r[1] for r in rays]).reshape(-1, 3).float().to(device)
    C = tr["images"].reshape(-1, 3).to(device)                                 # their colours
    model = build(config, preset).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 ** (s / steps))  # lr -> lr / 10
    curve, t0, t_eval = [], time.time(), 0.0
    for step in range(1, steps + 1):
        idx = torch.randint(len(O), (B,), device=device)             # random rays, all images
        out = model(O[idx], D[idx])
        loss = ((out["fine"][0] - C[idx]) ** 2).mean()
        if "coarse" in out:
            loss = loss + ((out["coarse"][0] - C[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % eval_every == 0:
            te0 = time.time()
            ps, _, _ = evaluate(model, data, views=[0, 1])
            t_eval += time.time() - te0
            curve.append([step, round(psnr(out["fine"][0], C[idx]), 3),
                          round(sum(ps) / len(ps), 3), round(time.time() - t0 - t_eval, 1)])
            print(f"{config} step {step} train {curve[-1][1]:.2f} test(2 views) {curve[-1][2]:.2f}"
                  f"  {curve[-1][3]:.0f}s", flush=True)
    train_s = time.time() - t0 - t_eval
    ps, derr, renders = evaluate(model, data)
    os.makedirs("ckpt", exist_ok=True)
    torch.save({"model": model.cpu().state_dict(), "config": config, "preset": preset,
                "renders": renders}, f"ckpt/{config}.pt")
    res = {"config": config, "preset": preset, "test_psnr": sum(ps) / len(ps),
           "test_psnr_each": ps, "depth_err": sum(derr) / len(derr), "curve": curve,
           "train_seconds": round(train_s), "steps": steps, "batch": B, "lr": lr,
           "device": device, "resolution": W, "n_train_views": len(tr["poses"]),
           "params": sum(p.numel() for p in model.parameters())}
    print(f"{config}: test PSNR {res['test_psnr']:.2f} dB, depth err {res['depth_err']:.3f}"
          f"  ({res['train_seconds']} s)")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+", help="names in CONFIGS, or 'all'")
    ap.add_argument("--preset", default="gpu", choices=list(PRESETS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=None, help="override the preset")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True             # TF32 matmuls on Ampere and newer
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("../../assets/nerf", exist_ok=True)
    names = list(CONFIGS) if args.configs == ["all"] else args.configs
    for n in names:
        res = train(n, args.preset, args.steps, args.device)
        json.dump(res, open(f"../../assets/nerf/{n}.json", "w"), indent=1)
