"""Fit an image: hash encoding + tiny MLP vs positional encoding + MLP.

A 256 x 256 view of the NeRF post's scene. Train on every other pixel (128 x 128 points, full batch),
test on the other pixels, so the held-out PSNR measures interpolation between training points.

    pe6, pe10    NeRF's positional encoding with L = 6 / 10, MLP 3 x 128 (as ../nerf/pe_fit.py)
    hash         L = 16, F = 2, T = 2^14, N_min = 8, N_max = 128 (= the training sampling rate), MLP 2 x 64
    hash_T10     T = 2^10: the fine levels collide a lot
    hash_fine    N_max = 512: the finest levels have vertices no training pixel touches

    python fit2d.py --device cuda     # -> ../../assets/triplane/fit2d.json, ckpt/fit2d.pt
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

from grids import HashGrid, n_params

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "geom3d"))
from camera import intrinsics, look_at, pixel_rays  # noqa: E402
from scene import render  # noqa: E402  (../nerf/scene.py, on the path via grids)

CONFIGS = {
    "pe6": dict(kind="pe", L=6),
    "pe10": dict(kind="pe", L=10),
    "hash": dict(kind="hash", log2_T=14, n_max=128),
    "hash_T10": dict(kind="hash", log2_T=10, n_max=128),
    "hash_fine": dict(kind="hash", log2_T=14, n_max=512),
}


class PE2(nn.Module):
    def __init__(self, L):
        super().__init__()
        self.L, self.out_dim = L, 2 + 4 * L

    def forward(self, x):
        xf = x[..., None, :] * (2.0 ** torch.arange(self.L, device=x.device) * math.pi)[:, None]
        return torch.cat([x, torch.sin(xf).flatten(-2), torch.cos(xf).flatten(-2)], -1)


def mlp(d_in, width, depth):
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, 3))


def build(cfg):
    if cfg["kind"] == "pe":
        enc = PE2(cfg["L"])
        return nn.Sequential(enc, mlp(enc.out_dim, 128, 3)), dict(lr=1e-3)
    enc = HashGrid(L=16, F=2, log2_T=cfg["log2_T"], n_min=8, n_max=cfg["n_max"], dim=2)
    return nn.Sequential(enc, mlp(enc.out_dim, 64, 2)), dict(lr=1e-2, betas=(0.9, 0.99), eps=1e-15)


def fit(img, cfg, steps=2000, log_every=50, seed=0):
    torch.manual_seed(seed)
    H, W = img.shape[:2]
    dev = img.device
    v, u = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev),
                          indexing="ij")
    xy = torch.stack([u, v], -1)                                     # (H, W, 2) in [-1, 1]
    tr = (slice(0, None, 2), slice(0, None, 2))
    mask = torch.ones(H, W, dtype=torch.bool, device=dev)
    mask[tr] = False                                                 # held-out pixels
    x_tr, y_tr = xy[tr].reshape(-1, 2), img[tr].reshape(-1, 3)
    net, opt_kw = build(cfg)
    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), **opt_kw)
    curve, t_train = [], 0.0
    for step in range(1, steps + 1):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        loss = ((torch.sigmoid(net(x_tr)) - y_tr) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_train += time.time() - t0
        if step % log_every == 0 or step == 1:
            with torch.no_grad():
                pred = torch.sigmoid(net(xy.reshape(-1, 2))).reshape(H, W, 3)
            p_tr = -10 * math.log10(((pred[tr] - img[tr]) ** 2).mean().item())
            p_te = -10 * math.log10(((pred[mask] - img[mask]) ** 2).mean().item())
            curve.append([step, round(t_train, 3), round(p_tr, 3), round(p_te, 3)])
    return pred.cpu(), curve, n_params(net)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    S = 256
    K = intrinsics(S, S, 40.0)
    o, d = pixel_rays(K, look_at((2.0, -1.4, 1.1), (0.0, 0.0, -0.1)), S, S)
    img = render(o.reshape(-1, 3), d.reshape(-1, 3))[0].reshape(S, S, 3).float().to(args.device)
    res, preds = {}, {}
    for name, cfg in CONFIGS.items():
        pred, curve, n = fit(img, cfg, args.steps)
        res[name] = {"cfg": cfg, "params": n, "train_psnr": curve[-1][2], "test_psnr": curve[-1][3],
                     "train_seconds": curve[-1][1], "curve": curve,
                     "curve_columns": ["step", "train_seconds", "train_psnr", "heldout_psnr"]}
        preds[name] = pred
        print(f"{name:10s} {n:8,d} params  train {curve[-1][2]:.2f} dB  held-out {curve[-1][3]:.2f} dB"
              f"  ({curve[-1][1]:.1f} s)", flush=True)
    res["device"] = args.device
    os.makedirs("ckpt", exist_ok=True)
    os.makedirs("../../assets/triplane", exist_ok=True)
    torch.save({"img": img.cpu(), "preds": preds}, "ckpt/fit2d.pt")
    json.dump(res, open("../../assets/triplane/fit2d.json", "w"), indent=1)
