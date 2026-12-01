"""Train 3D Gaussian Splatting on the synthetic scene of the NeRF post (../nerf/scene.py).

Optimization as in the paper and the official code: L1 + 0.2 D-SSIM, Adam with one learning rate
per parameter group, exponential decay for the positions, SH degree raised every 1000 steps,
adaptive density control (clone / split / prune every 100 steps between 500 and 15000, opacity
reset every 3000). Two rasterizers: the plain-PyTorch one in gs.py (--backend torch, every
Gaussian at every pixel) or gsplat's CUDA kernels (--backend gsplat, pip install gsplat).

    python ../nerf/scene.py --res 100 --n-train 100                        # once
    python train_gs.py all --backend gsplat --device cuda                  # four settings
    python train_gs.py full --backend torch --device cuda                  # own rasterizer
    python train_gs.py compare --device cuda                               # NeRF render time
    python train_gs.py full --preset cpu --steps 200                       # smoke run

Results: ../../assets/3dgs/<config>.json (gsplat) or <config>_torch.json; checkpoints with the
test renders: ckpt/<config>.pt or ckpt/<config>_torch.pt.
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

from gs import render, rgb_to_sh
import camera                              # ../geom3d, put on sys.path by gs.py  # noqa: E402
from rotations import quat_to_matrix      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "..", "nerf", "data", "scene.pt")
OUT = os.path.join(HERE, "..", "..", "assets", "3dgs")

CONFIGS = {
    "full": dict(init="points", densify=True, sh_degree=3),
    "no_densify": dict(init="points", densify=False, sh_degree=3),
    "sh0": dict(init="points", densify=True, sh_degree=0),
    "random_init": dict(init="random", densify=True, sh_degree=3),
}
# official defaults (arguments/__init__.py); "cpu" is a smoke run of the same code
PRESETS = {
    "gpu": dict(steps=30_000, n_points=5_000, n_random=100_000, lr_pos=1.6e-4, lr_pos_final=1.6e-6,
                lr_sh=2.5e-3, lr_opacity=0.025, lr_scale=5e-3, lr_rot=1e-3, lambda_dssim=0.2,
                densify_from=500, densify_until=15_000, densify_every=100, reset_every=3_000,
                grad_thresh=2e-4, percent_dense=0.01, min_opacity=0.005, max_screen=20,
                sh_every=1_000, max_gaussians=None),
    "cpu": dict(steps=1_000, n_points=1_000, n_random=2_000, lr_pos=1.6e-4, lr_pos_final=1.6e-6,
                lr_sh=2.5e-3, lr_opacity=0.025, lr_scale=5e-3, lr_rot=1e-3, lambda_dssim=0.2,
                densify_from=100, densify_until=600, densify_every=50, reset_every=300,
                grad_thresh=2e-4, percent_dense=0.01, min_opacity=0.005, max_screen=20,
                sh_every=100, max_gaussians=4_000),
}
SUFFIX = {"gsplat": "", "torch": "_torch"}     # output names: full.json, full_torch.json, ...
NAMES = ["means", "log_scales", "quats", "opacity_logit", "sh_dc", "sh_rest"]


# ------------------------------------------------------------------ initialization
def knn_log_scale(x, k=3, chunk=1024):
    """log sqrt(mean squared distance to the k nearest neighbours): the official init."""
    d2 = []
    for i in range(0, len(x), chunk):
        d = torch.cdist(x[i:i + chunk], x) ** 2                  # (chunk, N)
        d2.append(d.topk(k + 1, largest=False).values[:, 1:].mean(-1))   # drop the point itself
    return 0.5 * torch.log(torch.cat(d2).clamp(min=1e-7))


def point_cloud(data, n, noise=0.01, seed=0):
    """A stand-in for the SfM points: n surface points back-projected from the training views'
    true depth (plus noise), coloured by the training images. Cleaner than real SfM points."""
    g = torch.Generator().manual_seed(seed)
    tr, K, W, H = data["train"], data["K"], data["W"], data["H"]
    pts, cols = [], []
    for c2w, img, dep in zip(tr["poses"], tr["images"], tr["depths"]):
        o, d = camera.pixel_rays(K, c2w, W, H)
        hit = torch.isfinite(dep)
        pts.append((o + dep[..., None].double() * d)[hit]); cols.append(img[hit])
    pts, cols = torch.cat(pts).float(), torch.cat(cols)
    idx = torch.randperm(len(pts), generator=g)[:n]
    return pts[idx] + noise * torch.randn(len(idx), 3, generator=g), cols[idx]


def init_gaussians(kind, data, p, sh_degree, device):
    if kind == "points":
        xyz, rgb = point_cloud(data, p["n_points"])
    else:   # uniform in a box around the scene, grey (official: [-1.3, 1.3]^3 for Blender scenes)
        g = torch.Generator().manual_seed(0)
        xyz = (torch.rand(p["n_random"], 3, generator=g) * 2 - 1) * 1.2
        rgb = 0.5 + 0.05 * torch.rand(p["n_random"], 3, generator=g)
    xyz, rgb = xyz.to(device), rgb.to(device)
    N, Ksh = len(xyz), (sh_degree + 1) ** 2
    g = {"means": xyz,
         "log_scales": knn_log_scale(xyz)[:, None].repeat(1, 3),         # isotropic
         "quats": torch.tensor([1.0, 0, 0, 0], device=device).repeat(N, 1),   # identity
         "opacity_logit": torch.logit(torch.full((N,), 0.1, device=device)),  # alpha = 0.1
         "sh_dc": rgb_to_sh(rgb)[:, None],                                  # (N, 1, 3)
         "sh_rest": torch.zeros(N, Ksh - 1, 3, device=device)}              # (N, K - 1, 3)
    return {k: v.contiguous().requires_grad_(True) for k, v in g.items()}


# ------------------------------------------------------------------ optimizer bookkeeping
class GaussianAdam:
    """One Adam param group per attribute; densification edits tensors and Adam states together."""

    def __init__(self, g, lrs):
        self.g = g
        self.opt = torch.optim.Adam([{"params": [g[k]], "lr": lrs[k], "name": k} for k in NAMES],
                                    lr=0.0, eps=1e-15)

    def step(self):
        self.opt.step(); self.opt.zero_grad(set_to_none=True)

    def set_lr(self, name, lr):
        for grp in self.opt.param_groups:
            if grp["name"] == name:
                grp["lr"] = lr

    def _replace(self, fn):
        """fn(name, tensor, is_state) -> new tensor; applied to parameters and Adam moments."""
        for grp in self.opt.param_groups:
            k, old = grp["name"], grp["params"][0]
            st = self.opt.state.pop(old, None)
            new = fn(k, old.detach(), False).requires_grad_(True)
            if st is not None:
                st["exp_avg"] = fn(k, st["exp_avg"], True)
                st["exp_avg_sq"] = fn(k, st["exp_avg_sq"], True)
                self.opt.state[new] = st
            grp["params"][0] = new
            self.g[k] = new

    def keep(self, mask):
        self._replace(lambda k, t, s: t[mask])

    def append(self, new):
        self._replace(lambda k, t, s: torch.cat([t, torch.zeros_like(new[k]) if s else new[k]]))

    def set(self, name, value):   # e.g. opacity reset; its Adam moments restart from 0
        self._replace(lambda k, t, s: (torch.zeros_like(value) if s else value) if k == name else t)


# ------------------------------------------------------------------ adaptive density control
class DensityControl:
    def __init__(self, p, extent, n, device):
        self.p, self.extent = p, extent
        self.reset_stats(n, device)

    def reset_stats(self, n, device):
        self.grad = torch.zeros(n, device=device)      # sum of |d L / d mean2d| in NDC units
        self.count = torch.zeros(n, device=device)     # number of views where it was visible
        self.max_r = torch.zeros(n, device=device)     # largest screen radius seen (pixels)

    def accumulate(self, out, W, H):
        m2d = out["means2d"]                           # pixels; NDC = pixels / (W/2, H/2)
        g2 = None if m2d.grad is None else m2d.grad.reshape(-1, 2)
        if g2 is None:
            return
        vis = out["visible"]
        g_ndc = g2 * torch.tensor([W / 2, H / 2], device=g2.device)
        self.grad[vis] += g_ndc[vis].norm(dim=-1)
        self.count[vis] += 1
        self.max_r[vis] = torch.maximum(self.max_r[vis], out["radii"][vis].float())

    @torch.no_grad()
    def densify_and_prune(self, opt, prune_big):
        g, p = opt.g, self.p
        avg = self.grad / self.count.clamp(min=1)
        high = avg >= p["grad_thresh"]
        if p["max_gaussians"] is not None:             # the torch backend's memory budget
            room = max(p["max_gaussians"] - len(avg), 0)
            if high.sum() > room:
                thr = avg.topk(room).values.min() if room > 0 else math.inf
                high = high & (avg >= thr)
        big = torch.exp(g["log_scales"]).max(-1).values > p["percent_dense"] * self.extent
        clone, split = high & ~big, high & big
        n0 = len(avg)
        # clone: an identical copy (the next Adam step moves the two apart)
        new = {k: g[k][clone] for k in NAMES}
        # split: two samples from the Gaussian itself, scales divided by 1.6 (= 0.8 * 2)
        s = torch.exp(g["log_scales"][split]).repeat(2, 1)
        R = quat_to_matrix(g["quats"][split]).repeat(2, 1, 1)
        offs = (R @ (torch.randn_like(s) * s)[..., None])[..., 0]
        sp = {k: g[k][split].repeat(2, *[1] * (g[k].dim() - 1)) for k in NAMES}
        sp["means"] = sp["means"] + offs
        sp["log_scales"] = torch.log(s / 1.6)
        opt.append({k: torch.cat([new[k], sp[k]]) for k in NAMES})
        n1 = len(g["means"])
        # prune: the split originals, nearly transparent ones and (after the first reset) huge ones
        drop = torch.zeros(n1, dtype=torch.bool, device=avg.device)
        drop[:n0] = split
        drop |= torch.sigmoid(g["opacity_logit"]) < p["min_opacity"]
        if prune_big:
            max_r = torch.cat([self.max_r, torch.zeros(n1 - n0, device=avg.device)])
            drop |= max_r > p["max_screen"]
            drop |= torch.exp(g["log_scales"]).max(-1).values > 0.1 * self.extent
        opt.keep(~drop)
        self.reset_stats(len(g["means"]), avg.device)
        return int(clone.sum()), int(split.sum()), int(drop.sum())

    @torch.no_grad()
    def reset_opacity(self, opt):
        a = torch.sigmoid(opt.g["opacity_logit"]).clamp(max=0.01)
        opt.set("opacity_logit", torch.logit(a))


# ------------------------------------------------------------------ loss
def ssim(x, y, window=11, sigma=1.5):
    """SSIM of images (3, H, W) with an 11 x 11 Gaussian window, as in the official code."""
    g = torch.exp(-((torch.arange(window, device=x.device) - window // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).float()
    w = (g[:, None] @ g[None]).expand(3, 1, window, window).contiguous()
    f = lambda t: F.conv2d(t[None], w, padding=window // 2, groups=3)[0]   # noqa: E731
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mx * my + c1) * (2 * sxy + c2)) /
            ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))).mean()


def loss_fn(img, gt, lam):
    """(H, W, 3) images. L = (1 - lambda) L1 + lambda (1 - SSIM)."""
    a, b = img.permute(2, 0, 1), gt.permute(2, 0, 1)
    return (1 - lam) * (a - b).abs().mean() + lam * (1 - ssim(a, b))


# ------------------------------------------------------------------ rendering backends
def render_view(g, K, c2w, W, H, deg, bg, backend, chunk=4096):
    sh = torch.cat([g["sh_dc"], g["sh_rest"]], 1)
    if backend == "torch":
        params = {"means": g["means"], "log_scales": g["log_scales"], "quats": g["quats"],
                  "opacity_logit": g["opacity_logit"], "sh": sh}
        return render(params, K, c2w, W, H, deg, bg, chunk=chunk)
    from gsplat import rasterization              # gsplat >= 1.0
    w2c = torch.linalg.inv(c2w)
    img, alpha, meta = rasterization(
        g["means"], g["quats"], torch.exp(g["log_scales"]), torch.sigmoid(g["opacity_logit"]),
        sh, w2c[None], K[None], W, H, near_plane=0.2, eps2d=0.3, sh_degree=deg, packed=False,
        backgrounds=bg[None])
    means2d = meta["means2d"]                       # (1, N, 2), pixels
    if means2d.requires_grad:
        means2d.retain_grad()
    radii = meta["radii"][0]
    radii = radii.max(-1).values if radii.dim() == 2 else radii    # newer gsplat: (N, 2)
    return {"image": img[0], "alpha": alpha[0, ..., 0], "means2d": means2d, "radii": radii,
            "visible": radii > 0}


def expon_lr(step, lr0, lr1, steps):
    t = min(max(step / steps, 0.0), 1.0)
    return math.exp((1 - t) * math.log(lr0) + t * math.log(lr1))


def psnr(a, b):
    return (-10 * torch.log10(((a - b) ** 2).mean())).item()


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate(g, data, deg, bg, backend, device, views=None):
    te, K, W, H = data["test"], data["K"].float().to(device), data["W"], data["H"]
    views = range(len(te["poses"])) if views is None else views
    ps, ss, ims, ms = [], [], [], []
    for i in views:
        c2w = te["poses"][i].float().to(device)
        sync(device); t0 = time.time()
        img = render_view(g, K, c2w, W, H, deg, bg, backend)["image"].clamp(0, 1)
        sync(device); ms.append(1000 * (time.time() - t0))
        gt = te["images"][i].to(device)
        ps.append(psnr(img, gt)); ss.append(ssim(img.permute(2, 0, 1), gt.permute(2, 0, 1)).item())
        ims.append(img.cpu())
    return ps, ss, ims, ms


def scene_extent(poses):
    """1.1 x the largest distance from a camera center to their mean (official getNerfppNorm)."""
    c = poses[:, :3, 3]
    return 1.1 * (c - c.mean(0)).norm(dim=-1).max().item()


def train(config, preset="gpu", backend="torch", device="cpu", steps=None, seed=0):
    cfg, p = CONFIGS[config], dict(PRESETS[preset])
    if backend == "gsplat" and preset == "gpu":
        p["max_gaussians"] = None
    elif backend == "torch" and p["max_gaussians"] is None:
        p["max_gaussians"] = 20_000                     # every pixel x every Gaussian in memory
        p["n_random"] = min(p["n_random"], 20_000)
    steps = steps or p["steps"]
    torch.manual_seed(seed)
    data = torch.load(SCENE)
    K, W, H, tr = data["K"].float().to(device), data["W"], data["H"], data["train"]
    poses = tr["poses"].float().to(device)
    imgs = tr["images"].to(device)
    extent = scene_extent(tr["poses"].float())
    bg = torch.ones(3, device=device)                   # white background, like the data
    g = init_gaussians(cfg["init"], data, p, cfg["sh_degree"], device)
    lrs = {"means": p["lr_pos"] * extent, "log_scales": p["lr_scale"], "quats": p["lr_rot"],
           "opacity_logit": p["lr_opacity"], "sh_dc": p["lr_sh"], "sh_rest": p["lr_sh"] / 20}
    opt = GaussianAdam(g, lrs)
    dc = DensityControl(p, extent, len(g["means"]), device)
    curve, t0, t_eval, deg = [], time.time(), 0.0, 0
    eval_every = max(steps // 30, 1)
    perm = []
    for step in range(1, steps + 1):
        lr_pos = expon_lr(step, p["lr_pos"] * extent, p["lr_pos_final"] * extent, steps)
        opt.set_lr("means", lr_pos)
        if step % p["sh_every"] == 0:
            deg = min(deg + 1, cfg["sh_degree"])
        if not perm:                                     # each view once per epoch, random order
            perm = torch.randperm(len(poses)).tolist()
        i = perm.pop()
        out = render_view(g, K, poses[i], W, H, deg, bg, backend)
        loss = loss_fn(out["image"], imgs[i], p["lambda_dssim"])
        loss.backward()
        with torch.no_grad():
            if cfg["densify"] and step < p["densify_until"]:
                dc.accumulate(out, W, H)
                if step > p["densify_from"] and step % p["densify_every"] == 0:
                    dc.densify_and_prune(opt, prune_big=step > p["reset_every"])
                if step % p["reset_every"] == 0 or step == p["densify_from"]:   # white bg: also at 500
                    dc.reset_opacity(opt)
        opt.step()
        if step % eval_every == 0 or step == steps:
            te0 = time.time()
            ps, _, _, _ = evaluate(g, data, deg, bg, backend, device, views=[0, 1])
            t_eval += time.time() - te0
            curve.append([step, round(sum(ps) / len(ps), 3), len(g["means"]),
                          round(time.time() - t0 - t_eval, 1)])
            print(f"{config} step {step} test(2 views) {curve[-1][1]:.2f} dB  "
                  f"N={curve[-1][2]}  {curve[-1][3]:.0f}s", flush=True)
    train_s = time.time() - t0 - t_eval
    evaluate(g, data, deg, bg, backend, device, views=[0])           # warm-up for timing
    ps, ss, ims, ms = evaluate(g, data, deg, bg, backend, device)
    os.makedirs(os.path.join(HERE, "ckpt"), exist_ok=True)
    torch.save({"gaussians": {k: v.detach().cpu() for k, v in g.items()}, "config": config,
                "renders": ims, "sh_degree": deg},
               os.path.join(HERE, "ckpt", f"{config}{SUFFIX[backend]}.pt"))
    res = {"config": config, "preset": preset, "backend": backend, "device": device,
           "test_psnr": sum(ps) / len(ps), "test_psnr_each": ps, "test_ssim": sum(ss) / len(ss),
           "n_gaussians": len(g["means"]), "render_ms": sum(ms) / len(ms), "curve": curve,
           "train_seconds": round(train_s), "steps": steps, "resolution": W,
           "n_train_views": len(poses), "floats_per_gaussian": sum(v[0].numel() for v in g.values())}
    print(f"{config}: test PSNR {res['test_psnr']:.2f} dB, SSIM {res['test_ssim']:.4f}, "
          f"{res['n_gaussians']} Gaussians, {res['render_ms']:.1f} ms / image ({train_s:.0f} s)")
    return res


@torch.no_grad()
def compare_nerf(device):
    """Render time of the NeRF post's trained model (../nerf/ckpt/full.pt) on the same views."""
    sys.path.insert(0, os.path.join(HERE, "..", "nerf"))
    import nerf
    ck = torch.load(os.path.join(HERE, "..", "nerf", "ckpt", "full.pt"))
    model = nerf.build(ck["config"], ck["preset"])
    model.load_state_dict(ck["model"]); model.to(device).eval()
    data = torch.load(SCENE)
    K, W, H = data["K"], data["W"], data["H"]
    nerf.render_image(model, K, data["test"]["poses"][0], W, H)     # warm-up
    ms = []
    for c2w in data["test"]["poses"]:
        sync(device); t0 = time.time()
        nerf.render_image(model, K, c2w, W, H)
        sync(device); ms.append(1000 * (time.time() - t0))
    res = {"nerf_render_ms": sum(ms) / len(ms), "device": device}
    print(res)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+", help="names in CONFIGS, 'all', or 'compare'")
    ap.add_argument("--preset", default="gpu", choices=list(PRESETS))
    ap.add_argument("--backend", default="torch", choices=["torch", "gsplat"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=None, help="override the preset")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(OUT, exist_ok=True)
    if args.configs == ["compare"]:
        json.dump(compare_nerf(args.device), open(os.path.join(OUT, "compare.json"), "w"), indent=1)
        sys.exit()
    names = list(CONFIGS) if args.configs == ["all"] else args.configs
    for n in names:
        res = train(n, args.preset, args.backend, args.device, args.steps)
        json.dump(res, open(os.path.join(OUT, f"{n}{SUFFIX[args.backend]}.json"), "w"), indent=1)
