"""UV unwrapping, atlas packing, baking and texture transfer on a small mesh (post on UV and textures).

    python uv_atlas.py check     # LSCM, rasterizer and transfer sanity checks, ~5 s
    python uv_atlas.py run       # ~1-2 min -> assets/uv-texture/uv_atlas.json, figures via uv_atlas_figs.py

Needs numpy, scipy, trimesh and xatlas (pip install trimesh xatlas). CPU only.

1. Unwrapping one disk-shaped chart: planar projection vs LSCM (own implementation) vs xatlas.
2. Whole mesh with xatlas at three chart-cost settings: charts, seam length, distortion, utilisation.
3. Repacking charts (reordering texture patches) with a shelf packer, and moving an existing texture to
   the new layout: integer-texel moves are lossless, scaled / sub-texel moves resample and blur,
   repeated round trips accumulate blur.
4. Baking: a 3D colour field, per-vertex colours and coloured point clouds -> texture.
5. Padding (dilation) vs mipmap bleeding.
6. High-to-low normal baking by ray casting with a cage distance.
"""
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "assets", "uv-texture")
RES = 512


# ---------------------------------------------------------------- geometry
def radius(d, bumps=0.0):
    """Radial function of the blob along unit directions d (..., 3); `bumps` adds fine detail."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    r = 1 + 0.12 * np.sin(3 * x + 1) * np.sin(2 * y) + 0.08 * np.cos(4 * z)
    if bumps:
        r = r * (1 + bumps * np.sin(17 * x) * np.sin(17 * y + 0.5) * np.sin(17 * z + 1.0))
    return r


SCALE = np.array([1.0, 0.75, 0.6])


def blob(subdiv=4, bumps=0.0):
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=subdiv)
    d = m.vertices / np.linalg.norm(m.vertices, axis=1, keepdims=True)
    V = d * radius(d, bumps)[:, None] * SCALE
    return V.astype(np.float64), m.faces.astype(np.int64)


def implicit(x, bumps):
    """F(x) < 0 inside the (scaled) blob. Undo the anisotropic scale, then compare with the radius."""
    q = x / SCALE
    n = np.linalg.norm(q, axis=-1)
    return n - radius(q / n[..., None], bumps)


def colour_field(p):
    """Ground-truth 3D colour: smooth bands plus small dark dots (a stand-in for any 3D appearance)."""
    t = 0.5 + 0.5 * np.sin(7 * (p @ np.array([0.6, 0.5, 0.62])))
    c = (1 - t)[..., None] * np.array([0.85, 0.45, 0.2]) + t[..., None] * np.array([0.2, 0.55, 0.8])
    dots = (np.sin(23 * p[..., 0]) * np.sin(23 * p[..., 1]) * np.sin(23 * p[..., 2])) > 0.55
    return np.where(dots[..., None], 0.1, c)


def vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], n)
    return vn / np.linalg.norm(vn, axis=1, keepdims=True)


# ---------------------------------------------------------------- parameterisation
def local_frame(V, F):
    """Each triangle in its own 2D frame: (T, 3, 2) coordinates with vertex 0 at the origin."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1 = b - a; ex = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    n = np.cross(e1, c - a); n /= np.linalg.norm(n, axis=1, keepdims=True)
    ey = np.cross(n, ex)
    P = np.zeros((len(F), 3, 2))
    for k, p in enumerate([a, b, c]):
        P[:, k, 0] = ((p - a) * ex).sum(1); P[:, k, 1] = ((p - a) * ey).sum(1)
    return P


def lscm(V, F, pin=None):
    """Least squares conformal maps (Levy et al. 2002) on a disk-topology mesh. Returns UV (N, 2)."""
    P = local_frame(V, F)
    area2 = P[:, 1, 0] * P[:, 2, 1] - P[:, 1, 1] * P[:, 2, 0]           # twice the area
    rows, cols, vals = [], [], []
    for j in range(3):
        k, l = (j + 1) % 3, (j + 2) % 3
        wr = (P[:, l, 0] - P[:, k, 0]) / np.sqrt(area2)                  # W_j = (x_l - x_k) + i (y_l - y_k)
        wi = (P[:, l, 1] - P[:, k, 1]) / np.sqrt(area2)
        t = np.arange(len(F))
        # real part: wr*u - wi*v ; imaginary part: wi*u + wr*v
        rows += [2 * t, 2 * t, 2 * t + 1, 2 * t + 1]
        cols += [F[:, j], F[:, j] + len(V), F[:, j], F[:, j] + len(V)]
        vals += [wr, -wi, wi, wr]
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(2 * len(F), 2 * len(V)))
    if pin is None:                                                      # two far-apart vertices
        i0 = int(np.argmin(V[:, 0])); i1 = int(np.argmax(V[:, 0]))
        pin = {i0: (0.0, 0.0), i1: (1.0, 0.0)}
    fixed = np.zeros(2 * len(V), bool); x0 = np.zeros(2 * len(V))
    for i, (u, v) in pin.items():
        fixed[i] = fixed[i + len(V)] = True; x0[i], x0[i + len(V)] = u, v
    b = -A[:, fixed] @ x0[fixed]
    sol = lsqr(A[:, ~fixed], b, atol=1e-12, btol=1e-12, iter_lim=20000)[0]
    x = x0.copy(); x[~fixed] = sol
    return np.stack([x[:len(V)], x[len(V):]], 1)


def distortion(V, F, UV, chart=None):
    """Per-face singular values of the 3D->UV Jacobian, normalised so the total areas match.
    Returns conformal ratio s1/s2 (1 = angles kept), area ratio s1*s2 (1 = texel density uniform),
    and the fraction of flipped faces."""
    P = local_frame(V, F)
    X = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]], 2)            # (T, 2, 2) columns = edges
    U = np.stack([UV[F[:, 1]] - UV[F[:, 0]], UV[F[:, 2]] - UV[F[:, 0]]], 2)
    J = U @ np.linalg.inv(X)
    a3 = 0.5 * np.abs(np.linalg.det(X)); auv = 0.5 * np.linalg.det(U)
    J = J * np.sqrt(a3.sum() / np.abs(auv).sum())
    s = np.linalg.svd(J, compute_uv=False)
    chart = np.zeros(len(F), int) if chart is None else chart
    flip = 0                                     # a whole chart may be mirrored; count faces against its majority
    for c in np.unique(chart):
        sg = auv[chart == c] > 0
        flip += min(sg.sum(), (~sg).sum())
    return s[:, 0] / np.maximum(s[:, 1], 1e-12), s[:, 0] * s[:, 1], float(flip / len(F)), a3


def summarise(V, F, UV, chart=None):
    conf, area, flip, a3 = distortion(V, F, UV, chart)
    w = a3 / a3.sum()
    return {"conformal_mean": float((conf * w).sum()), "conformal_p95": float(np.percentile(conf, 95)),
            "area_ratio_p5": float(np.percentile(area, 5)), "area_ratio_p95": float(np.percentile(area, 95)),
            "area_log_std": float(np.sqrt((w * np.log(area) ** 2).sum() - (w * np.log(area)).sum() ** 2)),
            "flipped": flip}


def run_xatlas(V, F, max_cost=2.0, res=RES, padding=4, rotate=True):
    import xatlas
    a = xatlas.Atlas()
    a.add_mesh(V.astype(np.float32), F.astype(np.uint32))
    co = xatlas.ChartOptions(); co.max_cost = max_cost
    po = xatlas.PackOptions(); po.resolution = res; po.padding = padding; po.rotate_charts = rotate
    a.generate(co, po)
    vm, idx, uv = a[0]
    chart = np.full(len(F), -1)
    for c in range(a.get_mesh_chart_count(0)):
        ch = a.get_mesh_chart(0, c)
        chart[np.asarray(ch.faces)] = c
    return {"vmap": vm.astype(np.int64), "F": idx.astype(np.int64), "UV": uv.astype(np.float64),
            "chart": chart, "n_charts": int(a.chart_count), "W": int(a.width), "H": int(a.height),
            "utilization": float(a.utilization[0] if np.ndim(a.utilization) else a.utilization)}


def seam_length(V, F_orig, F_uv):
    """Total 3D length of mesh edges that are cut in the UV layout (the two sides use different UV vertices)."""
    e3 = {}
    for f3, fu in zip(F_orig, F_uv):
        for k in range(3):
            a, b = f3[k], f3[(k + 1) % 3]
            key = (min(a, b), max(a, b))
            uvk = (fu[k], fu[(k + 1) % 3]) if a < b else (fu[(k + 1) % 3], fu[k])
            e3.setdefault(key, []).append(uvk)
    L = 0.0
    for (a, b), sides in e3.items():
        if len(sides) == 2 and sides[0] != sides[1]:
            L += np.linalg.norm(V[a] - V[b])
    return float(L)


# ---------------------------------------------------------------- rasterisation in UV space
def raster(UVpix, F, W, H):
    """Texel-centre rasterisation of UV triangles (UV in pixel units). Returns face id map (H, W)
    (-1 = empty) and barycentric coordinates (H, W, 3)."""
    fid = np.full((H, W), -1, np.int64); bary = np.zeros((H, W, 3))
    T = UVpix[F]
    lo = np.floor(T.min(1) - 0.5).astype(int); hi = np.ceil(T.max(1) - 0.5).astype(int)
    for t in range(len(F)):
        x0, y0 = max(lo[t, 0], 0), max(lo[t, 1], 0); x1, y1 = min(hi[t, 0], W - 1), min(hi[t, 1], H - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        a, b, c = T[t]
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        l0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d
        l1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
        iy, ix = np.nonzero(inside)
        fid[iy + y0, ix + x0] = t
        bary[iy + y0, ix + x0] = np.stack([l0, l1, l2], -1)[iy, ix]
    return fid, bary


def texel_points(V3, F, fid, bary):
    """3D position of every covered texel (V3 indexed by F)."""
    m = fid >= 0
    P = np.zeros(fid.shape + (3,))
    P[m] = (V3[F[fid[m]]] * bary[m][..., None]).sum(1)
    return P, m


def bilinear(tex, uvpix):
    """Sample tex (H, W, C) at pixel coordinates (..., 2) (x, y), texel centres at +0.5. Clamp to edge."""
    H, W = tex.shape[:2]
    x = np.clip(uvpix[..., 0] - 0.5, 0, W - 1); y = np.clip(uvpix[..., 1] - 0.5, 0, H - 1)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, W - 1); y1 = np.minimum(y0 + 1, H - 1)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    return ((1 - fx) * (1 - fy) * tex[y0, x0] + fx * (1 - fy) * tex[y0, x1]
            + (1 - fx) * fy * tex[y1, x0] + fx * fy * tex[y1, x1])


def dilate(tex, mask, n):
    """Grow the texture n texels outwards: each empty texel takes the mean of its filled 8-neighbours."""
    tex = tex.copy(); mask = mask.copy()
    H, W = mask.shape
    for _ in range(n):
        acc = np.zeros_like(tex); cnt = np.zeros((H, W))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                sm = np.zeros((H, W), bool); st = np.zeros_like(tex)
                ys = slice(max(dy, 0), H + min(dy, 0)); yd = slice(max(-dy, 0), H + min(-dy, 0))
                xs = slice(max(dx, 0), W + min(dx, 0)); xd = slice(max(-dx, 0), W + min(-dx, 0))
                sm[yd, xd] = mask[ys, xs]; st[yd, xd] = tex[ys, xs]
                acc += st * sm[..., None]; cnt += sm
        new = (~mask) & (cnt > 0)
        tex[new] = acc[new] / cnt[new][:, None]; mask = mask | new
    return tex, mask


def mip(tex, mask=None):
    H, W = tex.shape[:2]
    t = tex[:H // 2 * 2, :W // 2 * 2].reshape(H // 2, 2, W // 2, 2, -1)
    if mask is None:
        return t.mean((1, 3))
    m = mask[:H // 2 * 2, :W // 2 * 2].reshape(H // 2, 2, W // 2, 2, 1)
    s = m.sum((1, 3))
    return (t * m).sum((1, 3)) / np.maximum(s, 1), s[..., 0] > 0


# ---------------------------------------------------------------- packing
def chart_boxes(UVpix, F, chart):
    """Per chart: faces, its UV vertices and bounding box in texels."""
    out = []
    for c in range(chart.max() + 1):
        f = np.nonzero(chart == c)[0]
        vids = np.unique(F[f])
        lo, hi = UVpix[vids].min(0), UVpix[vids].max(0)
        out.append({"faces": f, "verts": vids, "lo": lo, "size": hi - lo})
    return out


def shelf_pack(sizes, width, pad):
    """Shelf packing, tallest first. sizes: (K, 2) in texels. Returns offsets (K, 2) and used height."""
    order = np.argsort(-sizes[:, 1])
    off = np.zeros_like(sizes); x = y = shelf_h = 0.0
    for k in order:
        w, h = sizes[k] + 2 * pad
        if x + w > width:
            x, y, shelf_h = 0.0, y + shelf_h, 0.0
        off[k] = (x + pad, y + pad); x += w; shelf_h = max(shelf_h, h)
    return off, y + shelf_h


def repack(UVpix, F, chart, width, pad, scale=1.0, integer=True, angle=0.0):
    """Move every chart to a new place (optionally scaled / rotated). Returns new UV in pixels and the
    per-chart transform so a texture can be moved with it."""
    boxes = chart_boxes(UVpix, F, chart)
    sizes = np.array([b["size"] for b in boxes]) * scale
    if angle:
        c, s = np.cos(angle), np.sin(angle)
        R = np.array([[c, -s], [s, c]])
        sizes = np.array([np.ptp((UVpix[b["verts"]] - b["lo"]) * scale @ R.T, 0) for b in boxes])
    off, used_h = shelf_pack(np.ceil(sizes), width, pad)
    new = UVpix.copy()
    for b, o in zip(boxes, off):
        q = (UVpix[b["verts"]] - b["lo"]) * scale
        if angle:
            q = q @ R.T; q -= q.min(0)
        if integer:                                       # keep the sub-texel phase: texels map 1:1
            o = np.floor(o) + (b["lo"] - np.floor(b["lo"]))
        new[b["verts"]] = q + o
    return new, used_h


def transfer(tex_src, UVsrc_pix, UVdst_pix, F, W, H):
    """Move a texture from one UV layout to another of the same mesh: for each destination texel, find its
    face and barycentrics, evaluate the same point in the source layout and sample bilinearly."""
    fid, bary = raster(UVdst_pix, F, W, H)
    m = fid >= 0
    src_uv = (UVsrc_pix[F[fid[m]]] * bary[m][..., None]).sum(1)
    out = np.zeros((H, W, tex_src.shape[-1])); out[m] = bilinear(tex_src, src_uv)
    return out, m, fid, bary


def bake_field(V3, F, UVpix, W, H, field):
    fid, bary = raster(UVpix, F, W, H)
    P, m = texel_points(V3, F, fid, bary)
    tex = np.zeros((H, W, 3)); tex[m] = field(P[m])
    return tex, m, P


def rmse(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


# ---------------------------------------------------------------- experiments
def exp_chart():
    """1. One disk-shaped chart: the front cap of the blob."""
    V, F = blob(4)
    keep = (V[F][:, :, 2] > 0.02).all(1)
    Fc = F[keep]; used = np.unique(Fc); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    Vc, Fc = V[used], remap[Fc]
    res = {}
    planar = Vc[:, :2].copy()
    UVl = lscm(Vc, Fc)
    xa = run_xatlas(Vc, Fc, max_cost=1e6)                  # huge cost: allow a single chart if possible
    UVx = np.zeros((len(Vc), 2)); UVx[xa["vmap"]] = xa["UV"]
    for name, UV in [("planar", planar), ("lscm", UVl)]:
        res[name] = summarise(Vc, Fc, UV)
    res["xatlas_single"] = dict(summarise(Vc[xa["vmap"]], xa["F"], xa["UV"] * [xa["W"], xa["H"]], xa["chart"]),
                                charts=xa["n_charts"])
    res["faces"] = int(len(Fc))
    return res, (Vc, Fc, planar, UVl)


def exp_atlas():
    """2. Whole mesh: three chart-cost settings, then the same mesh with normal noise (like a generated mesh)."""
    V, F = blob(4)
    N = vertex_normals(V, F)
    res, keep = {}, {}
    cases = [("cost_0.02", V, 0.02), ("cost_0.1", V, 0.1), ("cost_2", V, 2.0)]
    for a in [0.003, 0.01, 0.03]:
        rng = np.random.default_rng(0)
        cases.append((f"noise_{a}", V + N * rng.normal(0, a, (len(V), 1)), 2.0))
    for name, Vm, cost in cases:
        xa = run_xatlas(Vm, F, max_cost=cost)
        s = summarise(Vm[xa["vmap"]], xa["F"], xa["UV"] * [xa["W"], xa["H"]], xa["chart"])
        s.update(charts=xa["n_charts"], utilization=xa["utilization"], seam=seam_length(Vm, F, xa["F"]),
                 atlas=[xa["W"], xa["H"]])
        res[name] = s; keep[name] = (Vm, xa)
    res["total_edge_length"] = float(sum(np.linalg.norm(V[F[:, k]] - V[F[:, (k + 1) % 3]], axis=1).sum()
                                         for k in range(3)) / 2)
    return res, (V, F, keep)


def exp_repack(V, F, xa):
    """3. Reorder texture patches: repack charts, move the baked texture, compare with a direct bake."""
    Fx, Vx = xa["F"], V[xa["vmap"]]
    W, H = xa["W"], xa["H"]
    UVa = xa["UV"] * np.array([W, H])
    texA, mA, _ = bake_field(Vx, Fx, UVa, W, H, colour_field)
    res = {"atlas_A": [W, H], "util_A": float(mA.mean())}
    out = {"A": (texA, mA, UVa)}
    for name, kw in {"move": dict(scale=1.0, integer=True), "move_subtexel": dict(scale=1.0, integer=False),
                     "shrink_0.7": dict(scale=0.7, integer=False), "rotate_30": dict(scale=1.0, integer=False,
                                                                                     angle=np.pi / 6)}.items():
        UVb, used_h = repack(UVa, Fx, xa["chart"], W, pad=4, **kw)
        Hb = int(np.ceil(used_h)) + 1
        if not kw.get("integer", True):
            UVb = UVb + 0.37                                # a sub-texel offset, as any free packer gives
        moved, mB, fid, bary = transfer(texA, UVa, UVb, Fx, W, Hb)
        direct, mD, _ = bake_field(Vx, Fx, UVb, W, Hb, colour_field)
        m = mB & mD
        res[name] = {"height": Hb, "util": float(mB.sum() / (W * Hb)),
                     "rmse_vs_direct_bake": rmse(moved[m], direct[m]),
                     "direct_bake_vs_truth": 0.0}
        out[name] = (moved, mB, UVb, Hb)
    # round trips A -> B (sub-texel) -> A ..., each one resamples once more
    UVb, used_h = repack(UVa, Fx, xa["chart"], W, pad=4, integer=False); UVb = UVb + 0.37
    Hb = int(np.ceil(used_h)) + 1
    t, trips = texA, {}
    for k in range(1, 9):
        tb, mb, _, _ = transfer(t, UVa, UVb, Fx, W, Hb)
        tb, _ = dilate(tb, mb, 2)
        t, ma, _, _ = transfer(tb, UVb, UVa, Fx, W, H)
        t, _ = dilate(t, ma, 2)
        if k in (1, 2, 4, 8):
            trips[k] = rmse(t[mA], texA[mA])
    res["round_trips_rmse"] = trips
    out["trip8"] = t
    return res, out


def exp_bake_sources(V, F, xa):
    """4. Per-vertex colours and coloured point clouds -> texture, against the 3D field."""
    import trimesh
    Fx, Vx = xa["F"], V[xa["vmap"]]
    W, H = xa["W"], xa["H"]
    UVa = xa["UV"] * np.array([W, H])
    fid, bary = raster(UVa, Fx, W, H)
    P, m = texel_points(Vx, Fx, fid, bary)
    truth = colour_field(P[m])
    res = {"vertex": {}, "points_nn": {}, "points_idw4": {}}
    imgs = {}
    # per-vertex colours: meshes of increasing density, each with its own atlas; texel colour =
    # barycentric interpolation of the vertex colours (what "bake vertex colours to texture" does)
    for sub in [3, 4, 5]:
        Vd, Fd = blob(sub)
        xd = run_xatlas(Vd, Fd, max_cost=2.0)
        Fdx, Vdx = xd["F"], Vd[xd["vmap"]]
        Wd, Hd = xd["W"], xd["H"]
        fd, bd = raster(xd["UV"] * np.array([Wd, Hd]), Fdx, Wd, Hd)
        Pd, md = texel_points(Vdx, Fdx, fd, bd)
        Cd = colour_field(Vdx)
        est = (Cd[Fdx[fd[md]]] * bd[md][..., None]).sum(1)
        res["vertex"][int(len(Vd))] = rmse(est, colour_field(Pd[md]))
        if sub == 4:
            img = np.zeros((Hd, Wd, 3)); img[md] = est; imgs["vertex_2562"] = img
    rng = np.random.default_rng(0)
    for n in [10_000, 100_000, 1_000_000]:
        pts, _ = trimesh.sample.sample_surface(trimesh.Trimesh(V, F, process=False), n, seed=1)
        col = colour_field(pts)
        tree = cKDTree(pts)
        d, nn = tree.query(P[m], k=4)
        est1 = col[nn[:, 0]]
        w = 1.0 / np.maximum(d, 1e-9)
        est4 = (col[nn] * w[..., None]).sum(1) / w.sum(1)[:, None]
        res["points_nn"][n] = rmse(est1, truth); res["points_idw4"][n] = rmse(est4, truth)
        if n == 100_000:
            img = np.zeros((H, W, 3)); img[m] = est4; imgs["points_100k"] = img
    img = np.zeros((H, W, 3)); img[m] = truth; imgs["truth"] = img
    res["texels"] = int(m.sum())
    return res, (imgs, m)


def exp_padding(tex, mask, levels=4):
    """5. Mipmap bleeding: in-chart texels at mip level L, naive (empty texels black) vs mask-aware mean."""
    res = {}
    ref, rm = [tex], [mask]
    for _ in range(levels):
        t, mm = mip(ref[-1], rm[-1]); ref.append(t); rm.append(mm)
    for pad in [0, 1, 2, 4, 8, 16]:
        t, tm = dilate(tex, mask, pad) if pad else (tex * mask[..., None], mask)
        t = t * tm[..., None]                                  # what is beyond the padding stays black
        row = {}
        for L in range(1, levels + 1):
            t = mip(t)
            row[L] = rmse(t[rm[L]], ref[L][rm[L]])
        res[pad] = row
    return res


def exp_normal_bake(res_tex=512):
    """6. High-to-low normal baking. Low: subdiv-2 blob (320 faces). High: same blob with fine bumps
    (analytic implicit). For each texel of the low atlas cast a ray along the interpolated low normal,
    within +-cage, find the high surface, store its normal (object space)."""
    bumps = 0.025
    V, F = blob(2)
    VN = vertex_normals(V, F)
    xa = run_xatlas(V, F, max_cost=2.0, res=res_tex)
    Fx, Vx, Nx = xa["F"], V[xa["vmap"]], VN[xa["vmap"]]
    W, H = xa["W"], xa["H"]
    UV = xa["UV"] * np.array([W, H])
    fid, bary = raster(UV, Fx, W, H)
    P, m = texel_points(Vx, Fx, fid, bary)
    N, _ = texel_points(Nx, Fx, fid, bary); N[m] /= np.linalg.norm(N[m], axis=1, keepdims=True)
    out = {"faces_low": int(len(F)), "atlas": [W, H]}

    def cast(p, n, cage, steps=96):
        ts = np.linspace(-cage, cage, steps)
        Fv = implicit(p[:, None] + ts[None, :, None] * n[:, None], bumps)       # (K, steps)
        sign = np.sign(Fv)
        # first crossing from outside (+) to inside (-) when walking inwards: search from +cage down
        cross = (sign[:, 1:] != sign[:, :-1])
        hit = cross.any(1)
        # take the crossing closest to t = 0
        idx = np.where(cross, np.abs(ts[:-1] + ts[1:])[None] / 2, np.inf).argmin(1)
        a, b = ts[idx], ts[idx + 1]
        for _ in range(30):                                                       # bisection
            c = 0.5 * (a + b)
            fa = implicit(p + a[:, None] * n, bumps); fc = implicit(p + c[:, None] * n, bumps)
            left = np.sign(fa) != np.sign(fc)
            b = np.where(left, c, b); a = np.where(left, a, c)
        x = p + (0.5 * (a + b))[:, None] * n
        e = 1e-5; g = np.zeros_like(x)
        for k in range(3):
            d = np.zeros(3); d[k] = e
            g[:, k] = (implicit(x + d, bumps) - implicit(x - d, bumps)) / (2 * e)
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        return np.where(hit[:, None], g, n), hit

    nmaps = {}
    for cage in [0.005, 0.02, 0.08]:
        g, hit = cast(P[m], N[m], cage)
        nm = np.zeros((H, W, 3)); nm[m] = g
        nmaps[cage] = nm
        out.setdefault("miss_fraction", {})[cage] = float(1 - hit.mean())
    # evaluate shading on random points of the low mesh: low normal vs normal map (several resolutions)
    rng = np.random.default_rng(0)
    t = rng.integers(0, len(Fx), 20000); r = rng.dirichlet([1, 1, 1], 20000)
    p = (Vx[Fx[t]] * r[..., None]).sum(1)
    n = (Nx[Fx[t]] * r[..., None]).sum(1); n /= np.linalg.norm(n, axis=1, keepdims=True)
    uv = (UV[Fx[t]] * r[..., None]).sum(1)
    true_n, _ = cast(p, n, 0.08)
    L = np.array([-0.4, 0.5, 0.77]); L /= np.linalg.norm(L)
    shade = lambda nn: np.clip(nn @ L, 0, 1)
    ang = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))
    out["low_normal"] = {"shading_rmse": rmse(shade(n), shade(true_n)), "angle_deg": float(ang(n, true_n).mean())}
    nm_full, _ = dilate(nmaps[0.08], m, 4)
    for rres in [64, 128, 256, 512]:
        k = W // rres if W >= rres else 1
        t_ = nm_full
        mm = m
        while t_.shape[1] > rres:
            t_, mm = mip(t_, mm)
        t_, _ = dilate(t_, mm, 2)
        s = t_.shape[1] / W
        nn = bilinear(t_, uv * s); nn /= np.linalg.norm(nn, axis=1, keepdims=True)
        out.setdefault("normal_map", {})[rres] = {"shading_rmse": rmse(shade(nn), shade(true_n)),
                                                 "angle_deg": float(ang(nn, true_n).mean())}
    return out, (V, F, xa, nmaps, m)


def run():
    os.makedirs(OUT, exist_ok=True)
    res, figs = {}, {}
    res["chart"], figs["chart"] = exp_chart()
    res["atlas"], figs["atlas"] = exp_atlas()
    V, F, keep = figs["atlas"]
    res["repack"], figs["repack"] = exp_repack(V, F, keep["cost_2"][1])
    res["bake_sources"], figs["bake_sources"] = exp_bake_sources(V, F, keep["cost_2"][1])
    texA, mA, _ = figs["repack"]["A"]
    res["padding"] = exp_padding(texA, mA)
    res["normal_bake"], figs["normal_bake"] = exp_normal_bake()
    json.dump(res, open(os.path.join(OUT, "uv_atlas.json"), "w"), indent=1)
    import pickle
    pickle.dump(figs, open("/tmp/uv_atlas_figs.pkl", "wb"))
    return res


def check():
    # LSCM is exact (zero energy) on a flat patch: it reproduces the plane up to a similarity
    g = np.linspace(0, 1, 6)
    X, Y = np.meshgrid(g, g); V = np.stack([X.ravel(), Y.ravel(), np.zeros(36)], 1)
    F = []
    for i in range(5):
        for j in range(5):
            a = i * 6 + j; F += [[a, a + 1, a + 7], [a, a + 7, a + 6]]
    F = np.array(F)
    V3 = V @ np.array([[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1]]).T * 2.0 + [0.3, -0.2, 1.0]   # rigid + scale
    UV = lscm(V3, F)
    conf, area, flip, _ = distortion(V3, F, UV)
    assert np.allclose(conf, 1, atol=1e-6) and np.allclose(area, 1, atol=1e-6) and flip == 0, (conf.max(), area)
    # the rasteriser covers each texel centre of a full-square layout exactly once
    UVp = V[:, :2] * 40
    fid, bary = raster(UVp, F, 40, 40)
    assert (fid >= 0).all() and np.allclose(bary.sum(-1), 1)
    # transfer with an integer-texel translation is lossless
    rng = np.random.default_rng(0)
    tex = rng.random((40, 40, 3))
    moved, m, _, _ = transfer(tex, UVp, UVp + [3, 5], F, 48, 48)
    assert np.allclose(moved[5:45, 3:43], tex)
    # dilation fills outwards, mip of a constant is constant
    t, mm = dilate(np.ones((8, 8, 1)) * (np.arange(8) < 3)[None, :, None], np.tile(np.arange(8) < 3, (8, 1)), 2)
    assert mm[:, :5].all() and not mm[:, 5:].any() and np.allclose(t[mm], 1)
    print("all checks passed")


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "check") == "check":
        check()
    else:
        r = run()
        print(json.dumps(r, indent=1, default=str)[:6000])
