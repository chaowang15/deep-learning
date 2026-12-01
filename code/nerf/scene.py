"""A small synthetic scene rendered by exact ray casting, used as "photos" for the NeRF experiment.

Scene (inside the cube [-1, 1]^3, world z up): a checkerboard plate, a red sphere, a blue box and a
thin yellow pillar. Lambertian shading plus a Phong highlight on the sphere, so the
colour of the sphere depends on the viewing direction. White background, like NeRF's Blender data.

    python scene.py --res 100 --n-train 100   # writes data/scene.pt (train / test views with poses)
"""
import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "geom3d"))
from camera import intrinsics, look_at, pixel_rays  # noqa: E402

LIGHT = F.normalize(torch.tensor([0.4, -0.5, 1.0], dtype=torch.float64), dim=0)
BOXES = [  # (min corner, max corner, colour)
    (torch.tensor([-0.95, -0.95, -0.42]), torch.tensor([0.95, 0.95, -0.38]), None),        # plate (checker)
    (torch.tensor([0.10, -0.75, -0.38]), torch.tensor([0.60, -0.25, 0.12]), (0.20, 0.35, 0.85)),  # blue box
    (torch.tensor([-0.70, 0.30, -0.38]), torch.tensor([-0.55, 0.45, 0.62]), (0.95, 0.75, 0.15)),  # pillar
]
SPHERE = (torch.tensor([-0.15, 0.10, 0.02]), 0.40, (0.85, 0.20, 0.20))


def _boxes_hit(o, d, lo, hi):
    inv = 1.0 / torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
    t0, t1 = (lo - o) * inv, (hi - o) * inv
    tmin, tmax = torch.minimum(t0, t1).amax(-1), torch.maximum(t0, t1).amin(-1)
    hit = (tmax >= tmin) & (tmax > 0)
    t = torch.where(tmin > 0, tmin, tmax)
    p = o + t[:, None] * d
    c, h = (lo + hi) / 2, (hi - lo) / 2
    q = (p - c) / h
    k = q.abs().argmax(-1)
    n = F.one_hot(k, 3).double() * torch.sign(q.gather(-1, k[:, None]))
    return torch.where(hit, t, torch.full_like(t, math.inf)), n


def render(o, d):
    """Ground-truth colour (N, 3) and depth along the ray (N,) for rays o + t d (d unit)."""
    N = len(o)
    t_best = torch.full((N,), math.inf, dtype=torch.float64)
    col = torch.ones(N, 3, dtype=torch.float64)
    for lo, hi, c in BOXES:
        t, n = _boxes_hit(o, d, lo.double(), hi.double())
        better = t < t_best
        p = o + t.clamp(max=1e9)[:, None] * d
        if c is None:   # checkerboard, 8 x 8 squares
            k = (torch.floor((p[:, 0] + 0.95) / 0.2375) + torch.floor((p[:, 1] + 0.95) / 0.2375)) % 2
            base = torch.where(k[:, None] > 0, torch.tensor([0.15, 0.15, 0.15]).double(),
                               torch.tensor([0.92, 0.92, 0.88]).double())
        else:
            base = torch.tensor(c, dtype=torch.float64).expand(N, 3)
        shade = 0.35 + 0.65 * (n @ LIGHT).clamp(min=0)
        col = torch.where(better[:, None], base * shade[:, None], col)
        t_best = torch.where(better, t, t_best)
    c0, r, c = SPHERE
    oc = o - c0.double()
    b = (oc * d).sum(-1)
    disc = b ** 2 - ((oc ** 2).sum(-1) - r ** 2)
    t = -b - disc.clamp(min=0).sqrt()
    t = torch.where((disc > 0) & (t > 0), t, torch.full_like(t, math.inf))
    better = t < t_best
    p = o + t.clamp(max=1e9)[:, None] * d
    n = F.normalize(p - c0.double(), dim=-1)
    h = F.normalize(LIGHT - d, dim=-1)                       # Blinn-Phong half vector
    spec = (n * h).sum(-1).clamp(min=0) ** 40
    base = torch.tensor(c, dtype=torch.float64)
    sc = base * (0.35 + 0.65 * (n @ LIGHT).clamp(min=0))[:, None] + 0.6 * spec[:, None]
    col = torch.where(better[:, None], sc.clamp(max=1), col)
    t_best = torch.where(better, t, t_best)
    return col, t_best


def make_views(n, W, H, fov, seed, radius=2.7):
    g = torch.Generator().manual_seed(seed)
    K = intrinsics(W, H, fov)
    poses, imgs, depths = [], [], []
    for i in range(n):
        az = 2 * math.pi * torch.rand(1, generator=g).item()
        el = math.radians(15 + 50 * torch.rand(1, generator=g).item())
        eye = (radius * math.cos(el) * math.cos(az), radius * math.cos(el) * math.sin(az), radius * math.sin(el))
        c2w = look_at(eye, (0.0, 0.0, -0.1))
        o, d = pixel_rays(K, c2w, W, H)
        col, t = render(o.reshape(-1, 3), d.reshape(-1, 3))
        poses.append(c2w); imgs.append(col.reshape(H, W, 3)); depths.append(t.reshape(H, W))
    return K, torch.stack(poses), torch.stack(imgs).float(), torch.stack(depths).float()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=100, help="image width = height in pixels")
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--n-test", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(2)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    W = H = args.res
    out = {}
    for split, n, seed in [("train", args.n_train, 0), ("test", args.n_test, 1)]:
        K, P, I, D = make_views(n, W, H, 40.0, seed)
        out[split] = {"poses": P, "images": I, "depths": D}
    out["K"], out["W"], out["H"] = K, W, H
    os.makedirs("data", exist_ok=True)
    torch.save(out, "data/scene.pt")
    print("saved data/scene.pt", {k: tuple(v["images"].shape) for k, v in out.items() if isinstance(v, dict)})
