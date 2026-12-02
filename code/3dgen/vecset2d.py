"""A 2D vecset autoencoder (3DShape2VecSet-style) on random 2D shapes.

Companion code for the post "Vecset 路线" (3D generation series, post 3). CPU only, a few minutes.

    python vecset2d.py check      # shapes, FPS, attention shapes; < 5 s
    python vecset2d.py run        # trains 5 settings, ~20 min on 4 CPU threads, -> assets/3dgen-vecset/vecset2d.json (+ .pt in /tmp)
    python vecset2d_figs.py       # figures

Shapes: unions of 1-3 random circles / rotated boxes in [-1, 1]^2. Input: 256 boundary points.
Encoder: M point queries chosen by farthest point sampling (or M learnable queries) cross-attend to
all input points, KL bottleneck to C0 channels. Decoder: self-attention over the M latents, then each
query point cross-attends to them and an MLP outputs a truncated SDF.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "assets", "3dgen-vecset")
TRUNC = 0.2          # TSDF truncation
N_IN = 256           # input surface points per shape
torch.set_num_threads(4)


# ---------------------------------------------------------------- data
def random_shape(rng):
    """A union of 1-3 primitives: (kind, centre, size, angle)."""
    prims = []
    for _ in range(rng.integers(1, 4)):
        kind = rng.integers(0, 2)                       # 0 circle, 1 box
        c = rng.uniform(-0.45, 0.45, 2)
        s = rng.uniform(0.15, 0.4, 2)
        prims.append((kind, c, s, rng.uniform(0, np.pi)))
    return prims


def sdf_prim(p, prim):
    kind, c, s, a = prim
    q = p - c
    if kind == 0:
        return np.linalg.norm(q, axis=-1) - s[0]
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    q = np.abs(q @ R) - s
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def sdf_shape(p, prims):
    return np.min([sdf_prim(p, pr) for pr in prims], axis=0)    # union = min


def boundary_points(prims, n, rng):
    """n points on the boundary of the union (points on one primitive's boundary not inside another)."""
    pts = []
    while sum(len(x) for x in pts) < n:
        for kind, c, s, a in prims:
            t = rng.uniform(0, 2 * np.pi, 4 * n)
            if kind == 0:
                q = c + s[0] * np.stack([np.cos(t), np.sin(t)], -1)
            else:                                        # uniform along the box perimeter
                u = rng.uniform(0, 4, 4 * n); side = u.astype(int); f = u - side
                loc = np.zeros((4 * n, 2))
                loc[side == 0] = np.stack([-1 + 2 * f[side == 0], -np.ones((side == 0).sum())], -1)
                loc[side == 1] = np.stack([np.ones((side == 1).sum()), -1 + 2 * f[side == 1]], -1)
                loc[side == 2] = np.stack([1 - 2 * f[side == 2], np.ones((side == 2).sum())], -1)
                loc[side == 3] = np.stack([-np.ones((side == 3).sum()), 1 - 2 * f[side == 3]], -1)
                R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                q = c + (loc * s) @ R.T
            keep = sdf_shape(q, prims) > -1e-6
            pts.append(q[keep])
    P = np.concatenate(pts)
    return P[rng.choice(len(P), n, replace=False)]


def make_sample(rng, n_query=1024):
    prims = random_shape(rng)
    X = boundary_points(prims, N_IN, rng)
    uni = rng.uniform(-1, 1, (n_query // 2, 2))
    near = X[rng.integers(0, N_IN, n_query // 2)] + rng.normal(0, 0.03, (n_query // 2, 2))
    Q = np.concatenate([uni, near])
    y = np.clip(sdf_shape(Q, prims), -TRUNC, TRUNC)
    return X.astype(np.float32), Q.astype(np.float32), y.astype(np.float32), prims


def make_set(n, seed):
    rng = np.random.default_rng(seed)
    S = [make_sample(rng) for _ in range(n)]
    X = torch.tensor(np.stack([s[0] for s in S])); Q = torch.tensor(np.stack([s[1] for s in S]))
    y = torch.tensor(np.stack([s[2] for s in S]))
    return X, Q, y, [s[3] for s in S]


# ---------------------------------------------------------------- model
def fps(x, m):
    """Farthest point sampling. x: (B, N, 2) -> indices (B, m)."""
    B, N, _ = x.shape
    idx = torch.zeros(B, m, dtype=torch.long)
    dist = torch.full((B, N), float("inf"))
    far = torch.zeros(B, dtype=torch.long)                   # start from point 0
    for i in range(m):
        idx[:, i] = far
        d = ((x - x[torch.arange(B), far][:, None]) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        far = dist.argmax(-1)
    return idx


class Fourier(nn.Module):
    """Fourier features of 2D coordinates, then a linear layer to width d."""
    def __init__(self, d, n_freq=8):
        super().__init__()
        self.register_buffer("freq", 2.0 ** torch.arange(n_freq) * math.pi)
        self.lin = nn.Linear(2 + 4 * n_freq, d)

    def forward(self, p):
        x = p[..., None] * self.freq                         # (..., 2, F)
        x = torch.cat([p, x.sin().flatten(-2), x.cos().flatten(-2)], -1)
        return self.lin(x)


class CrossAttn(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.nq, self.nkv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, q, kv, need_weights=False):
        a, w = self.attn(self.nq(q), self.nkv(kv), self.nkv(kv), need_weights=need_weights,
                         average_attn_weights=True)
        q = q + a
        return q + self.mlp(q), w


class SelfAttn(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.n = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        h = self.n(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(x)


class VecSetVAE(nn.Module):
    def __init__(self, m=16, d=128, c0=8, n_self=3, query="point"):
        super().__init__()
        self.m, self.query = m, query
        self.embed = Fourier(d)
        if query == "learned":
            self.latent_q = nn.Parameter(torch.randn(m, d) * 0.02)
        self.enc = CrossAttn(d)
        self.to_mu, self.to_logvar = nn.Linear(d, c0), nn.Linear(d, c0)   # KL bottleneck d -> C0
        self.from_z = nn.Linear(c0, d)
        self.blocks = nn.ModuleList([SelfAttn(d) for _ in range(n_self)])
        self.dec = CrossAttn(d)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def encode(self, X, sample=True):
        e = self.embed(X)                                     # (B, N, d)
        if self.query == "point":
            idx = fps(X, self.m)
            q = torch.gather(e, 1, idx[..., None].expand(-1, -1, e.shape[-1]))  # embedded FPS points
        else:
            q = self.latent_q.expand(X.shape[0], -1, -1)
        h, _ = self.enc(q, e)                                 # (B, M, d)
        mu, logvar = self.to_mu(h), self.to_logvar(h).clamp(-10, 5)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if sample else mu
        return z, mu, logvar

    def decode(self, z, Q, need_weights=False):
        x = self.from_z(z)
        for b in self.blocks:
            x = b(x)
        o, w = self.dec(self.embed(Q), x, need_weights=need_weights)   # query points attend to latents
        return self.head(o)[..., 0], w

    def forward(self, X, Q):
        z, mu, logvar = self.encode(X)
        pred, _ = self.decode(z, Q)
        kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(-1).mean()
        return pred, kl


# ---------------------------------------------------------------- train / eval
SETTINGS = {
    "m4": dict(m=4), "m16": dict(m=16), "m64": dict(m=64),
    "m16_learned": dict(m=16, query="learned"),
    "m16_c32": dict(m=16, c0=32),
}


def grid_eval(model, prims_list, X, res=96):
    """IoU of the decoded occupancy and mean |SDF error| within 0.05 of the surface, on a res^2 grid."""
    g = np.linspace(-1, 1, res, dtype=np.float32)
    G = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    ious, errs = [], []
    with torch.no_grad():
        z, _, _ = model.encode(X, sample=False)
        for i, prims in enumerate(prims_list):
            pred = model.decode(z[i:i + 1], torch.tensor(G)[None])[0][0].numpy()
            gt = np.clip(sdf_shape(G, prims), -TRUNC, TRUNC)
            a, b = pred < 0, gt < 0
            ious.append((a & b).sum() / max((a | b).sum(), 1))
            near = np.abs(gt) < 0.05
            errs.append(np.abs(pred - gt)[near].mean())
    return float(np.mean(ious)), float(np.mean(errs))


def train(name, cfg, data, test, steps=2000, bs=32, nq=512, seed=0):
    torch.manual_seed(seed)
    model = VecSetVAE(**cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps, pct_start=0.05)
    X, Q, y, _ = data
    t0, curve = time.time(), []
    for it in range(steps):
        i = torch.randint(0, len(X), (bs,))
        j = torch.randint(0, Q.shape[1], (nq,))               # a random half of the query points
        pred, kl = model(X[i], Q[i][:, j])
        rec = (pred - y[i][:, j]).abs().mean()
        loss = rec + 1e-4 * kl
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 250 == 0 or it == steps - 1:
            curve.append([it, rec.item()])
    sec = time.time() - t0
    iou, err = grid_eval(model, test[3], test[0])
    nparam = sum(p.numel() for p in model.parameters())
    print(f"{name}: IoU {iou:.4f}  near-surface |err| {err:.4f}  {sec:.0f}s  params {nparam}")
    torch.save(model.state_dict(), f"/tmp/vecset2d_{name}.pt")
    return {"cfg": cfg, "iou": iou, "err": err, "sec": sec, "params": nparam, "curve": curve,
            "latent_numbers": cfg.get("m", 16) * cfg.get("c0", 8)}


def run():
    os.makedirs(OUT, exist_ok=True)
    data = make_set(4000, seed=1)
    test = make_set(100, seed=2)
    res = {name: train(name, cfg, data, test) for name, cfg in SETTINGS.items()}
    json.dump(res, open(os.path.join(OUT, "vecset2d.json"), "w"), indent=1)


def check():
    rng = np.random.default_rng(0)
    X, Q, y, prims = make_sample(rng)
    assert X.shape == (N_IN, 2) and Q.shape == (1024, 2)
    assert np.abs(sdf_shape(X, prims)).max() < 1e-6          # input points lie on the boundary
    Xt = torch.tensor(X)[None]
    idx = fps(Xt, 16)
    assert len(set(idx[0].tolist())) == 16                    # FPS picks distinct points
    model = VecSetVAE(m=16)
    pred, kl = model(Xt, torch.tensor(Q)[None])
    assert pred.shape == (1, 1024)
    z, _, _ = model.encode(Xt)
    assert z.shape == (1, 16, 8)                              # M latents, C0 channels
    # permutation invariance of the decoder w.r.t. the latent set (no positional encoding)
    perm = torch.randperm(16)
    a = model.decode(z, torch.tensor(Q)[None])[0]
    b = model.decode(z[:, perm], torch.tensor(Q)[None])[0]
    assert torch.allclose(a, b, atol=1e-5)
    print("all checks passed")


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
