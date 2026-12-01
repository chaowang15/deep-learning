"""Feature grids + a small decoder, in plain PyTorch: dense voxels, multiresolution hash encoding,
triplanes (and TensoRF's VM factorization), all usable in place of the NeRF MLP.

Conventions (shared by every encoder here):
- positions x live in the box [-1, 1]^d (d = 3, or 2 for the image experiment);
- grids store values on vertices, vertex i of an axis with R vertices sits at -1 + 2 i / (R - 1),
  which is grid_sample's align_corners=True;
- a 3D volume is a tensor (C, R, R, R) indexed [c, z, y, x], a plane (C, R, R) indexed [c, v, u]:
  grid_sample reads the last coordinate axis as width, so x -> W, y -> H, z -> D.
"""
import itertools
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nerf"))
from nerf import posenc  # noqa: E402

PRIMES = (1, 2654435761, 805459861)   # Instant-NGP's pi_1, pi_2, pi_3 (pi_1 = 1 on purpose)


def trilinear(grid, x):
    """Reference trilinear interpolation, written out: grid (C, R, R, R) [c, z, y, x], x (P, 3)."""
    R = grid.shape[-1]
    u = (x + 1) / 2 * (R - 1)                          # continuous vertex coordinates in [0, R-1]
    i0 = u.floor().long().clamp(0, R - 2)              # lower corner of the cell
    w = u - i0                                         # position inside the cell, in [0, 1]^3
    out = 0
    for c in itertools.product((0, 1), repeat=3):      # the 8 corners
        c = torch.tensor(c)
        wt = torch.where(c.bool(), w, 1 - w).prod(-1)  # (1-w) for a 0 corner, w for a 1 corner
        i = i0 + c
        out = out + wt[:, None] * grid[:, i[:, 2], i[:, 1], i[:, 0]].T
    return out                                         # (P, C)


def sample_volume(grid, x):
    """Same as trilinear(), with grid_sample: grid (C, D, H, W), x (P, 3) -> (P, C)."""
    g = x.view(1, -1, 1, 1, 3)                         # (x, y, z) -> (W, H, D)
    f = F.grid_sample(grid[None], g, mode="bilinear", align_corners=True)   # (1, C, P, 1, 1)
    return f.view(grid.shape[0], -1).T


class DenseGrid(nn.Module):
    """A dense voxel grid of C-dim features, R^3 C parameters."""

    def __init__(self, res=128, C=8):
        super().__init__()
        self.out_dim = C
        self.grid = nn.Parameter(torch.empty(C, res, res, res).uniform_(-1e-4, 1e-4))

    def forward(self, x):
        return sample_volume(self.grid, x)

    def tv(self):
        g = self.grid
        return sum(((g.narrow(k, 1, g.shape[k] - 1) - g.narrow(k, 0, g.shape[k] - 1)) ** 2).mean()
                   for k in (1, 2, 3))


class HashGrid(nn.Module):
    """Multiresolution hash encoding (Mueller et al. 2022) for x in [-1, 1]^dim.

    Level l has N_l = floor(N_min b^l) cells per axis, i.e. (N_l + 1)^dim vertices. Levels with at
    most T vertices are stored densely (1:1); finer levels share a table of T entries through the
    spatial hash h(i) = (i_1 pi_1 xor i_2 pi_2 xor i_3 pi_3) mod T. Output: L*F features.
    """

    def __init__(self, L=16, F=2, log2_T=19, n_min=16, n_max=2048, dim=3):
        super().__init__()
        self.dim, self.T, self.out_dim = dim, 2 ** log2_T, L * F
        self.b = math.exp((math.log(n_max) - math.log(n_min)) / (L - 1)) if L > 1 else 1.0
        self.res = [math.floor(n_min * self.b ** l + 1e-6) for l in range(L)]   # N_max exactly
        self.dense = [(n + 1) ** dim <= self.T for n in self.res]
        sizes = [(n + 1) ** dim if dn else self.T for n, dn in zip(self.res, self.dense)]
        self.tables = nn.ParameterList(
            [nn.Parameter(torch.empty(s, F).uniform_(-1e-4, 1e-4)) for s in sizes])
        corners = list(itertools.product((0, 1), repeat=dim))          # offsets of the 2^d corners
        self.register_buffer("corners", torch.tensor(corners))
        self.register_buffer("primes", torch.tensor(PRIMES[:dim]))

    def index(self, ijk, l):
        """Integer vertex coordinates (..., dim) of level l -> row in that level's table."""
        if self.dense[l]:
            n1 = self.res[l] + 1
            return sum(ijk[..., k] * n1 ** k for k in range(self.dim))
        h = ijk[..., 0] * self.primes[0]
        for k in range(1, self.dim):
            h = h ^ (ijk[..., k] * self.primes[k])
        return h & (self.T - 1)                         # T is a power of 2: same as mod T

    def forward(self, x):
        u = ((x + 1) / 2).clamp(0, 1)                   # [-1, 1]^dim -> [0, 1]^dim
        feats = []
        for l, n in enumerate(self.res):
            p = u * n
            p0 = p.floor().long().clamp(max=n - 1)      # cell index; u = 1 goes to the last cell
            w = p - p0                                  # (P, dim) position inside the cell
            idx = self.index(p0[:, None] + self.corners, l)                    # (P, 2^dim)
            wt = torch.where(self.corners.bool(), w[:, None], 1 - w[:, None]).prod(-1)
            feats.append((wt[..., None] * self.tables[l][idx]).sum(1))         # (P, F)
        return torch.cat(feats, -1)


class Triplane(nn.Module):
    """Three axis-aligned feature planes XY, XZ, YZ (3 R^2 C parameters).

    A point is projected onto each plane, each plane is sampled bilinearly, and the three
    C-dim features are fused by "sum" (EG3D), "prod" (K-Planes) or "concat" (3C features).
    """
    PLANES = ((0, 1), (0, 2), (1, 2))                   # (width axis, height axis) of each plane

    def __init__(self, res=128, C=16, fuse="sum"):
        super().__init__()
        self.fuse = fuse
        self.out_dim = 3 * C if fuse == "concat" else C
        lo, hi = (0.1, 0.5) if fuse == "prod" else (-1e-4, 1e-4)   # products of ~0 have no gradient
        self.planes = nn.Parameter(torch.empty(3, C, res, res).uniform_(lo, hi))

    def sample(self, x):
        """x (P, 3) -> (3, P, C): the bilinearly interpolated feature on each plane."""
        g = torch.stack([x[:, [a, b]] for a, b in self.PLANES])[:, :, None]   # (3, P, 1, 2)
        f = F.grid_sample(self.planes, g, mode="bilinear", align_corners=True)  # (3, C, P, 1)
        return f[..., 0].permute(0, 2, 1)

    def forward(self, x):
        f = self.sample(x)
        if self.fuse == "sum":
            return f.sum(0)
        if self.fuse == "prod":
            return f.prod(0)
        return torch.cat(tuple(f), -1)

    def tv(self):
        p = self.planes
        return (((p[..., 1:, :] - p[..., :-1, :]) ** 2).mean()
                + ((p[..., 1:] - p[..., :-1]) ** 2).mean())


class VMGrid(nn.Module):
    """TensoRF's vector-matrix factorization: for each of the 3 modes, R matrix factors on a plane
    times R vector factors along the remaining axis. Returns the 3R component values; TensoRF's
    appearance matrix B is the first linear layer of whatever decoder follows. 3 R (N^2 + N) params.
    """
    VEC = (2, 1, 0)                                     # plane XY pairs with the Z vector, etc.

    def __init__(self, res=128, R=16):
        super().__init__()
        self.out_dim = 3 * R
        self.mats = nn.Parameter(0.1 * torch.randn(3, R, res, res))
        self.vecs = nn.Parameter(0.1 * torch.randn(3, R, res, 1))

    def forward(self, x):
        g = torch.stack([x[:, [a, b]] for a, b in Triplane.PLANES])[:, :, None]   # (3, P, 1, 2)
        m = F.grid_sample(self.mats, g, mode="bilinear", align_corners=True)[..., 0]
        z = torch.zeros_like(x[:, 0])
        gv = torch.stack([torch.stack([z, x[:, k]], -1) for k in self.VEC])[:, :, None]
        v = F.grid_sample(self.vecs, gv, mode="bilinear", align_corners=True)[..., 0]
        return (m * v).permute(2, 0, 1).reshape(len(x), -1)                     # (P, 3R)


class GridField(nn.Module):
    """Instant-NGP-style decoder on top of any encoder: a 1-hidden-layer density MLP whose 16
    outputs (the first one is the raw density) feed, with the encoded view direction, a
    2-hidden-layer colour MLP. Instant-NGP encodes d with spherical harmonics; we reuse NeRF's
    posenc(d, 4)."""

    def __init__(self, enc, hidden=64, geo=16, L_d=4):
        super().__init__()
        self.enc, self.L_d = enc, L_d
        self.density = nn.Sequential(nn.Linear(enc.out_dim, hidden), nn.ReLU(), nn.Linear(hidden, geo))
        self.color = nn.Sequential(nn.Linear(geo + 3 + 6 * L_d, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, x, d):
        h = self.density(self.enc(x))
        sigma = F.softplus(h[..., 0] - 1)
        rgb = torch.sigmoid(self.color(torch.cat([h, posenc(d, self.L_d)], -1)))
        return sigma, rgb


class OccupancyGrid:
    """A res^3 bitfield over [-1, 1]^3 marking cells that may contain density (Instant-NGP, app. E.2).
    Every `every` steps: decay the cached density, re-query the field at a random point of each
    cell (all cells during warm-up, then a random half), threshold."""

    def __init__(self, res=64, thresh=0.75, decay=0.95, every=16, warmup=256, device="cpu"):
        self.res, self.thresh, self.decay, self.every, self.warmup = res, thresh, decay, every, warmup
        self.density = torch.zeros(res ** 3, device=device)
        self.bits = torch.ones(res ** 3, dtype=torch.bool, device=device)
        r = torch.arange(res, device=device)
        k, j, i = torch.meshgrid(r, r, r, indexing="ij")
        self.cells = torch.stack([i, j, k], -1).view(-1, 3)    # flat index = k res^2 + j res + i

    def flat(self, x):
        ijk = ((x + 1) / 2 * self.res).long().clamp(0, self.res - 1)
        return (ijk[..., 2] * self.res + ijk[..., 1]) * self.res + ijk[..., 0]

    @torch.no_grad()
    def update(self, field, step, chunk=2 ** 18):
        if step % self.every:
            return
        sel = torch.arange(len(self.cells), device=self.cells.device)
        if step > self.warmup:
            sel = sel[torch.rand(len(sel), device=sel.device) < 0.5]
        x = (self.cells[sel] + torch.rand(len(sel), 3, device=sel.device)) / self.res * 2 - 1
        d = F.normalize(torch.ones_like(x), dim=-1)            # density does not depend on d
        sigma = torch.cat([field(x[i:i + chunk], d[i:i + chunk])[0] for i in range(0, len(x), chunk)])
        self.density *= self.decay
        self.density[sel] = torch.maximum(self.density[sel], sigma)
        self.bits = self.density > min(self.density.mean().item(), self.thresh)

    def __call__(self, x):
        return self.bits[self.flat(x)]


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def hash_params(L=16, F=2, log2_T=19, n_min=16, n_max=2048, dim=3):
    """Hand count of the hash tables: sum over levels of min(T, (N_l + 1)^dim) * F."""
    b = math.exp((math.log(n_max) - math.log(n_min)) / (L - 1))
    res = [math.floor(n_min * b ** l + 1e-6) for l in range(L)]
    return sum(min(2 ** log2_T, (n + 1) ** dim) * F for n in res)
