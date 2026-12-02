"""Marching Cubes vs Dual Contouring on analytic SDFs, plus the UDF double-layer problem.

Companion code for the post "从 mesh 到训练数据，再从场回到 mesh" (3D generation series, post 2).
Only NumPy, SciPy (KD-tree) and scikit-image (reference Marching Cubes / Marching Squares).

    python contour.py check     # numerical checks, about 1 s
    python contour.py run       # -> assets/3dgen-mesh/contour.json, about 20 s
"""
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes, find_contours

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "assets", "3dgen-mesh")
LO, HI = -1.0, 1.0


# ---------------------------------------------------------------- analytic fields
def rot_matrix(deg_z=30.0, deg_x=20.0):
    a, b = np.radians(deg_z), np.radians(deg_x)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return Rz @ Rx


R_BOX = rot_matrix()
H_BOX = 0.5  # half size


def sdf_box(p, h=H_BOX, R=R_BOX):
    """Exact SDF of a rotated cube (negative inside). p: (..., 3)."""
    q = np.abs(p @ R) - h                      # world -> box frame (rows are points)
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(q.max(-1), 0.0)
    return outside + inside


def sdf_sphere(p, r=0.6):
    return np.linalg.norm(p, axis=-1) - r


# an open disk: radius 0.6, in the plane through the origin with normal N_DISK
N_DISK = R_BOX[:, 2]


def udf_disk(p, r=0.6, n=N_DISK):
    """Unsigned distance to an open disk (a surface with a boundary, no inside/outside)."""
    z = p @ n
    inplane = p - z[..., None] * n
    rho = np.linalg.norm(inplane, axis=-1)
    return np.sqrt(z ** 2 + np.maximum(rho - r, 0.0) ** 2)


def grad(f, p, eps=1e-5):
    """Central-difference gradient of a field; for an SDF this is the surface normal."""
    g = np.zeros_like(p)
    for k in range(p.shape[-1]):
        d = np.zeros(p.shape[-1]); d[k] = eps
        g[..., k] = (f(p + d) - f(p - d)) / (2 * eps)
    return g


def sample_grid(f, n, dim=3):
    """Values of f at the (n+1)^dim corners of an n^dim cell grid over [LO, HI]^dim."""
    xs = np.linspace(LO, HI, n + 1)
    P = np.stack(np.meshgrid(*([xs] * dim), indexing="ij"), -1)
    return f(P.reshape(-1, dim)).reshape((n + 1,) * dim), (HI - LO) / n


# ---------------------------------------------------------------- 2D: marching squares and dual contouring
def marching_squares(F, h):
    """Segments of the zero contour. F: (n+1, n+1) corner values, F[i, j] at (LO + i h, LO + j h)."""
    n = F.shape[0] - 1
    segs = []
    for i in range(n):
        for j in range(n):
            c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]      # corners, counter-clockwise
            v = [F[a, b] for a, b in c]
            pts = []
            for e in range(4):                                       # edge e joins corner e and e+1
                a, b = e, (e + 1) % 4
                if (v[a] < 0) != (v[b] < 0):
                    t = v[a] / (v[a] - v[b])                          # linear interpolation, eq. (MC-1)
                    pa, pb = np.array(c[a], float), np.array(c[b], float)
                    pts.append(LO + h * (pa + t * (pb - pa)))
            if len(pts) == 2:
                segs.append(pts)
            elif len(pts) == 4:                                      # saddle: decide by the cell centre
                centre = np.mean(v)
                if (centre < 0) == (v[0] < 0):
                    segs += [[pts[0], pts[1]], [pts[2], pts[3]]]
                else:
                    segs += [[pts[3], pts[0]], [pts[1], pts[2]]]
    return np.array(segs)


def solve_qef(ATA, ATb, mass, reg):
    """argmin_v sum_k (n_k . (v - p_k))^2 + reg |v - mass|^2, batched over cells."""
    d = ATA.shape[-1]
    A = ATA + reg * np.eye(d)
    b = ATb + reg * mass
    return np.linalg.solve(A, b[..., None])[..., 0]


def dual_contour_2d(f, n, reg=0.02):
    """2D Dual Contouring: one vertex per sign-changing cell (from a QEF), one segment per crossing edge."""
    F, h = sample_grid(f, n, dim=2)
    ATA = np.zeros((n, n, 2, 2)); ATb = np.zeros((n, n, 2)); cnt = np.zeros((n, n)); msum = np.zeros((n, n, 2))
    edges = []                                                    # (cell a, cell b) pairs
    for axis in range(2):
        s0 = [slice(None)] * 2; s1 = [slice(None)] * 2
        s0[axis] = slice(0, n); s1[axis] = slice(1, n + 1)
        a, b = F[tuple(s0)], F[tuple(s1)]
        cross = (a < 0) != (b < 0)
        idx = np.argwhere(cross)
        t = a[cross] / (a[cross] - b[cross])
        p = LO + h * idx.astype(float); p[:, axis] += t * h
        nrm = grad(f, p); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        o = 1 - axis
        for e, (pi, ni) in enumerate(zip(p, nrm)):
            cells = []
            for d in (-1, 0):
                c = idx[e].copy(); c[o] += d
                if 0 <= c[o] < n:
                    cells.append(tuple(c))
                    ATA[c[0], c[1]] += np.outer(ni, ni); ATb[c[0], c[1]] += ni * (ni @ pi)
                    cnt[c[0], c[1]] += 1; msum[c[0], c[1]] += pi
            if len(cells) == 2:
                edges.append(cells)
    act = cnt > 0
    V = np.zeros((n, n, 2))
    V[act] = solve_qef(ATA[act], ATb[act], msum[act] / cnt[act][:, None], reg)
    return np.array([[V[a], V[b]] for a, b in edges])


# ---------------------------------------------------------------- 3D Dual Contouring
def dual_contour(f, n, reg=0.02, clamp=True):
    """3D Dual Contouring of the zero level set of f on an n^3 grid over [LO, HI]^3.

    Hermite data: for every grid edge with a sign change, the crossing point p (linear interpolation)
    and the unit normal n = grad f / |grad f| at p. Every cell touched by such edges gets one vertex
    v = argmin sum (n.(v-p))^2 + reg |v - mean(p)|^2. Each crossing edge is shared by 4 cells; their 4
    vertices make one quad, split into 2 triangles. Returns (verts (V,3), faces (F,3), stats).
    """
    F, h = sample_grid(f, n)
    ATA = np.zeros((n, n, n, 3, 3)); ATb = np.zeros((n, n, n, 3))
    cnt = np.zeros((n, n, n)); msum = np.zeros((n, n, n, 3))
    quads, qnorm = [], []
    for axis in range(3):
        s0 = [slice(None)] * 3; s1 = [slice(None)] * 3
        s0[axis] = slice(0, n); s1[axis] = slice(1, n + 1)
        a, b = F[tuple(s0)], F[tuple(s1)]
        cross = (a < 0) != (b < 0)
        idx = np.argwhere(cross)                                  # start corner of each crossing edge
        t = a[cross] / (a[cross] - b[cross])
        p = LO + h * idx.astype(float); p[:, axis] += t * h       # crossing point, eq. (MC-1)
        nrm = grad(f, p); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        o1, o2 = [k for k in range(3) if k != axis]
        ring = [(-1, -1), (0, -1), (0, 0), (-1, 0)]                # the 4 cells around the edge, in order
        cells = np.zeros((len(idx), 4, 3), int)
        for r, (d1, d2) in enumerate(ring):
            c = idx.copy(); c[:, o1] += d1; c[:, o2] += d2
            cells[:, r] = c
        ok = np.all((cells >= 0) & (cells < n), axis=(1, 2))      # drop edges on the domain boundary
        for r in range(4):
            c = cells[:, r][ok]
            ci = (c[:, 0], c[:, 1], c[:, 2])
            np.add.at(ATA, ci, nrm[ok][:, :, None] * nrm[ok][:, None, :])
            np.add.at(ATb, ci, nrm[ok] * np.sum(nrm[ok] * p[ok], -1, keepdims=True))
            np.add.at(cnt, ci, 1); np.add.at(msum, ci, p[ok])
        quads.append(cells[ok]); qnorm.append(nrm[ok])
    act = cnt > 0
    mass = msum[act] / cnt[act][:, None]
    v = solve_qef(ATA[act], ATb[act], mass, reg)
    n_clamped = 0
    if clamp:                                                     # keep each vertex inside its own cell
        lo = LO + h * np.argwhere(act)
        vc = np.clip(v, lo, lo + h)
        n_clamped = int(np.sum(np.any(np.abs(vc - v) > 1e-12, -1)))
        v = vc
    vid = -np.ones((n, n, n), int); vid[act] = np.arange(act.sum())
    quads = np.concatenate(quads); qnorm = np.concatenate(qnorm)
    Q = vid[quads[..., 0], quads[..., 1], quads[..., 2]]          # (m, 4) vertex ids
    # orient: the quad normal must agree with grad f (pointing outside)
    qn = np.cross(v[Q[:, 1]] - v[Q[:, 0]], v[Q[:, 2]] - v[Q[:, 0]])
    flip = np.sum(qn * qnorm, -1) < 0
    Q[flip] = Q[flip][:, ::-1]
    faces = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    return v, faces, {"clamped": n_clamped, "cells": int(act.sum())}


def mc(f, n, level=0.0):
    """Marching Cubes (scikit-image, Lewiner variant) on the same grid as dual_contour."""
    F, h = sample_grid(f, n)
    v, faces, _, _ = marching_cubes(F, level=level, spacing=(h, h, h))
    return v + LO, faces


# ---------------------------------------------------------------- metrics
def sample_mesh(v, faces, m, rng):
    tri = v[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=-1)
    k = rng.choice(len(faces), m, p=area / area.sum())
    u, w = rng.random(m), rng.random(m)
    s = np.sqrt(u)
    bary = np.stack([1 - s, s * (1 - w), s * w], -1)
    return np.einsum("mk,mkd->md", bary, tri[k]), area.sum()


def sample_box_surface(m, rng, h=H_BOX, R=R_BOX):
    face = rng.integers(0, 6, m)
    q = rng.uniform(-h, h, (m, 3))
    ax, sg = face % 3, np.where(face < 3, 1.0, -1.0)
    q[np.arange(m), ax] = sg * h
    return q @ R.T                                               # box frame -> world


def sample_box_edges(m, rng, h=H_BOX, R=R_BOX):
    """Points on the 12 edges of the cube."""
    e = rng.integers(0, 12, m)
    ax = e // 4
    q = np.zeros((m, 3))
    q[np.arange(m), ax] = rng.uniform(-h, h, m)
    s1 = np.where(e % 2 == 0, h, -h); s2 = np.where((e // 2) % 2 == 0, h, -h)
    o1 = (ax + 1) % 3; o2 = (ax + 2) % 3
    q[np.arange(m), o1] = s1; q[np.arange(m), o2] = s2
    return q @ R.T


def box_corners(h=H_BOX, R=R_BOX):
    c = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
    return c @ R.T


def face_normal_error(f, v, faces):
    """Angle (deg) between each face normal and the true normal at the face centroid."""
    tri = v[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ok = np.linalg.norm(fn, axis=-1) > 1e-14
    fn = fn[ok] / np.linalg.norm(fn[ok], axis=-1, keepdims=True)
    g = grad(f, tri[ok].mean(1)); g /= np.linalg.norm(g, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.abs(np.sum(fn * g, -1)), -1, 1)))


def evaluate(f, v, faces, gt_surface, gt_edges=None, gt_corners=None, m=300_000, seed=0):
    rng = np.random.default_rng(seed)
    ps, area = sample_mesh(v, faces, m, rng)
    tree = cKDTree(ps)
    acc = np.abs(f(ps))                                       # mesh -> true surface (exact SDF)
    comp = tree.query(gt_surface)[0]                          # true surface -> mesh
    ang = face_normal_error(f, v, faces)
    out = {
        "verts": int(len(v)), "faces": int(len(faces)), "area": float(area),
        "chamfer": float(0.5 * (acc.mean() + comp.mean())),
        "acc_mean": float(acc.mean()), "acc_p99": float(np.quantile(acc, 0.99)),
        "normal_mean_deg": float(ang.mean()), "normal_gt10_frac": float(np.mean(ang > 10)),
    }
    if gt_edges is not None:
        out["edge_err"] = float(tree.query(gt_edges)[0].mean())
    if gt_corners is not None:
        out["corner_err"] = float(tree.query(gt_corners)[0].mean())
    return out


def components(faces, nv):
    """Connected components of a triangle mesh (vertex union-find over faces)."""
    parent = np.arange(nv)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b, c in faces:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra; parent[find(rc)] = ra
    roots = np.array([find(i) for i in range(nv)])
    used = np.unique(faces)
    return len(np.unique(roots[used]))


def weld(v, faces, tol=1e-9):
    """Merge duplicated vertices (scikit-image already does; kept for safety)."""
    key = np.round(v / tol).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.ravel()[faces]


# ---------------------------------------------------------------- experiments
def run():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    gt_box = sample_box_surface(200_000, rng)
    gt_edge = sample_box_edges(20_000, rng)
    gt_corner = box_corners()
    g = rng.normal(size=(200_000, 3)); gt_sph = 0.6 * g / np.linalg.norm(g, axis=-1, keepdims=True)
    res = {"box": {}, "sphere": {}}
    for n in (16, 32, 64):
        for name, f, gt, ge, gc in (("box", sdf_box, gt_box, gt_edge, gt_corner),
                                    ("sphere", sdf_sphere, gt_sph, None, None)):
            t0 = time.time(); vm, fm = mc(f, n); tm = time.time() - t0
            t0 = time.time(); vd, fd, st = dual_contour(f, n); td = time.time() - t0
            res[name][n] = {
                "mc": {**evaluate(f, vm, fm, gt, ge, gc), "sec": tm},
                "dc": {**evaluate(f, vd, fd, gt, ge, gc), "sec": td, **st},
            }
            print(name, n, "MC", {k: round(x, 5) for k, x in res[name][n]["mc"].items()})
            print(name, n, "DC", {k: round(x, 5) for k, x in res[name][n]["dc"].items()})

    # UDF of an open disk: the common "UDF - eps, then MC" trick
    n = 64
    h = (HI - LO) / n
    udf = {"n": n, "h": h, "true_area": float(np.pi * 0.6 ** 2), "eps": {}}
    for k in (0.5, 1.0, 2.0):
        eps = k * h
        v, fa = mc(udf_disk, n, level=eps)
        rng = np.random.default_rng(1)
        ps, area = sample_mesh(v, fa, 200_000, rng)
        side = np.sign(ps @ N_DISK)
        udf["eps"][k] = {
            "eps": eps, "faces": int(len(fa)), "area": float(area),
            "area_ratio": float(area / udf["true_area"]),
            "components": components(fa, len(v)),
            "frac_above": float(np.mean(side > 0)),
            "mean_dist_to_disk": float(udf_disk(ps).mean()),
        }
        print("udf", k, udf["eps"][k])
    # closed surface (sphere r = 0.6) given only as UDF: MC at eps gives an outer and an inner shell
    usph = lambda p: np.abs(sdf_sphere(p))
    v, fa = mc(usph, n, level=h)
    r = np.linalg.norm(v, axis=-1)
    udf["sphere"] = {"eps": h, "components": components(fa, len(v)),
                     "outer_r": float(r[r > 0.6].mean()), "inner_r": float(r[r < 0.6].mean())}
    print("udf sphere", udf["sphere"])
    res["udf"] = udf

    # the same disk, made "watertight" by thickening, then the plate is thinner than a voxel
    plate = {}
    for thick in (0.5, 0.25):                           # half-thickness in voxels at n = 32
        n = 32; h = (HI - LO) / n; tt = thick * h
        f = lambda p, tt=tt: udf_disk(p) - tt
        v, fa = mc(f, n)
        vd, fd, _ = dual_contour(f, n)
        plate[thick] = {"mc_faces": int(len(fa)), "mc_components": components(fa, len(v)),
                        "dc_faces": int(len(fd))}
        print("thin plate", thick, plate[thick])
    res["thin_plate"] = plate

    json.dump(res, open(os.path.join(OUT, "contour.json"), "w"), indent=1)


def check():
    # 1. exact SDFs
    assert abs(sdf_box(np.array([0.0, 0.0, 0.0])) + H_BOX) < 1e-12
    p = box_corners()[0] * 1.5
    assert abs(sdf_box(p) - np.linalg.norm(box_corners()[0]) * 0.5) < 1e-9
    # 2. 2D: marching squares agrees with scikit-image's find_contours (same algorithm)
    sq = lambda p: np.linalg.norm(p, axis=-1) - 0.6
    F, h = sample_grid(sq, 20, dim=2)
    segs = marching_squares(F, h)
    L_ours = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=-1).sum()
    L_sk = sum(np.linalg.norm(np.diff(c, axis=0), axis=-1).sum() * h for c in find_contours(F, 0.0))
    assert abs(L_ours - L_sk) < 1e-9, (L_ours, L_sk)
    # 3. DC vertices from the QEF lie on the cube's planes to machine precision
    v, fa, _ = dual_contour(sdf_box, 16)
    tri = v[fa]
    print("DC vertex |sdf| median", np.median(np.abs(sdf_box(v))))
    assert np.median(np.abs(sdf_box(v))) < 1e-9
    # 4. DC mesh is closed: every edge is used by exactly 2 faces
    e = np.sort(np.concatenate([fa[:, [0, 1]], fa[:, [1, 2]], fa[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    assert np.all(c == 2), np.bincount(c)
    # 5. orientation: signed volume of the DC cube is close to 1 (side 1)
    vol = np.sum(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))) / 6
    print("DC cube volume", vol)
    assert abs(vol - 1.0) < 0.02
    print("all checks passed")


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
