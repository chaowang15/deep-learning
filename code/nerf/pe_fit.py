"""Spectral bias in 2D: fit an image with an MLP on (u, v), with positional encoding of L frequencies.

Train on every other pixel of a 96 x 96 view of the synthetic scene (48 x 48 points), test on all
pixels. 6 values of L x 1500 full-batch steps on 2304 points: about a minute on a GPU (not timed),
a few minutes on a laptop CPU.

    python pe_fit.py --device cuda     # -> ../../assets/nerf/pe_fit.json, ckpt/pe_fit.pt
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "../geom3d")
from camera import intrinsics, look_at, pixel_rays  # noqa: E402
from scene import render  # noqa: E402

LS = [0, 2, 4, 6, 8, 10]


def posenc2(x, L):
    """Same gamma as nerf.posenc, for 2D inputs."""
    if L == 0:
        return x
    xf = x[..., None, :] * (2.0 ** torch.arange(L, device=x.device) * math.pi)[:, None]
    return torch.cat([x, torch.sin(xf).flatten(-2), torch.cos(xf).flatten(-2)], -1)


def fit(img, L, steps=1500, width=128, seed=0):
    torch.manual_seed(seed)
    H, W = img.shape[:2]
    dev = img.device
    v, u = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev),
                          indexing="ij")
    xy = torch.stack([u, v], -1)                                    # (H, W, 2) in [-1, 1]
    tr = (slice(0, None, 2), slice(0, None, 2))                     # every other pixel
    x_tr, y_tr = posenc2(xy[tr].reshape(-1, 2), L), img[tr].reshape(-1, 3)
    net = nn.Sequential(nn.Linear(x_tr.shape[1], width), nn.ReLU(), nn.Linear(width, width),
                        nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 3)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(steps):
        loss = ((torch.sigmoid(net(x_tr)) - y_tr) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = torch.sigmoid(net(posenc2(xy.reshape(-1, 2), L))).reshape(H, W, 3)
    mse_tr = ((pred[tr] - img[tr]) ** 2).mean()
    mask = torch.ones(H, W, dtype=torch.bool, device=dev)
    mask[tr] = False                                                # held-out pixels only
    mse_te = ((pred[mask] - img[mask]) ** 2).mean()
    return pred.cpu(), -10 * math.log10(mse_tr.item()), -10 * math.log10(mse_te.item())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    S = 96
    K = intrinsics(S, S, 40.0)
    c2w = look_at((2.0, -1.4, 1.1), (0.0, 0.0, -0.1))
    o, d = pixel_rays(K, c2w, S, S)
    img = render(o.reshape(-1, 3), d.reshape(-1, 3))[0].reshape(S, S, 3).float().to(args.device)
    res, preds, t0 = {}, {}, time.time()
    for L in LS:
        pred, p_tr, p_te = fit(img, L)
        res[L] = {"train_psnr": p_tr, "test_psnr": p_te}
        preds[L] = pred
        print(f"L={L:2d}  train {p_tr:.2f} dB  held-out {p_te:.2f} dB  ({time.time() - t0:.0f}s)")
    res["seconds"] = round(time.time() - t0)
    os.makedirs("ckpt", exist_ok=True)
    torch.save({"img": img.cpu(), "preds": preds}, "ckpt/pe_fit.pt")
    json.dump(res, open("../../assets/nerf/pe_fit.json", "w"), indent=1)
