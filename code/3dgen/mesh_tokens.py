"""How long is a mesh as a token sequence?  (3D generation series, post 6)

CPU-only experiment for the post "可用资产：自回归 mesh、部件拆分和自动绑定".

  python mesh_tokens.py check   # small sanity checks (< 2 s)
  python mesh_tokens.py run     # -> assets/3dgen-assets/mesh_tokens.json (~20 s)

Four serialisations of the same triangle mesh are compared:

  naive   every face writes its 3 vertices, 3 quantised coordinates each: 9 tokens/face
          (PolyGen / MeshGPT-style ordering, no compression)
  strip   faces visited so that the next face shares an edge with the previous one
          when possible; a face that shares an edge writes which edge (1 token) and its new
          vertex (3 tokens), a face that does not share an edge restarts (1 + 9 tokens)
  patch   BPT-style: pick the vertex touching the most unvisited faces, write it once,
          then walk its unvisited faces around it and write each ring vertex once
          (3 tokens per vertex, 1 separator token per patch)
  strip+block / patch+block  same traversals, each vertex written as (block, offset) with the block
          token skipped when it repeats the previous vertex's block

All counts are exact for the given traversal; the schemes are simplified versions of the
published ones (no special handling beyond what is written here), so the ratios show the
mechanism, not the papers' exact numbers.
"""
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "assets", "3dgen-assets")


# ---------------------------------------------------------------- meshes
def radius(d, bumps=0.0):
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    r = 1 + 0.25 * np.sin(3 * x) * np.cos(2 * y) + 0.15 * np.cos(4 * z + 1)
    if bumps:
        r = r * (1 + bumps * np.sin(17 * x) * np.sin(17 * y + 0.5) * np.sin(17 * z + 1.0))
    return r


def blob(subdiv=5, bumps=0.0):
    s = trimesh.creation.icosphere(subdivisions=subdiv)
    d = s.vertices / np.linalg.norm(s.vertices, axis=1, keepdims=True)
    return trimesh.Trimesh(d * radius(d, bumps)[:, None] * [1, 0.75, 0.6], s.faces, process=True)


def decimate(m, n_faces):
    import fast_simplification
    V, F = fast_simplification.simplify(m.vertices.astype(np.float32), m.faces.astype(np.int32),
                                        target_reduction=1 - n_faces / len(m.faces))
    return trimesh.Trimesh(V, F, process=True)


def chair():
    """A low-poly 'artist' mesh: a chair made of 8 boxes (seat, back, 4 legs, 2 rails)."""
    parts = []
    def box(ext, ctr):
        b = trimesh.creation.box(extents=ext); b.apply_translation(ctr); parts.append(b)
    box([1, 0.1, 1], [0, 0.5, 0]); box([1, 1, 0.1], [0, 1.05, -0.45])
    for sx in (-0.45, 0.45):
        for sz in (-0.45, 0.45):
            box([0.08, 0.5, 0.08], [sx, 0.2, sz])
    box([0.9, 0.06, 0.06], [0, 0.15, 0.45]); box([0.9, 0.06, 0.06], [0, 0.15, -0.45])
    return trimesh.util.concatenate(parts)


def normalise(m):
    V = m.vertices - m.bounds.mean(0)
    return V / np.abs(V).max() * 0.5          # into [-0.5, 0.5]^3 like MeshAnything


# ---------------------------------------------------------------- quantisation
def quantise(V, bits):
    n = 2 ** bits
    return np.clip(np.floor((V + 0.5) * n), 0, n - 1).astype(np.int64)


def quant_stats(m, bits):
    V = normalise(m)
    q = quantise(V, bits)
    back = (q + 0.5) / 2 ** bits - 0.5
    err = np.linalg.norm(back - V, axis=1)
    # faces whose three vertices collapse to fewer than 3 distinct grid points
    key = q[:, 0] * 2 ** (2 * bits) + q[:, 1] * 2 ** bits + q[:, 2]
    fk = key[m.faces]
    degenerate = np.mean((fk[:, 0] == fk[:, 1]) | (fk[:, 1] == fk[:, 2]) | (fk[:, 0] == fk[:, 2]))
    merged = 1 - len(np.unique(key)) / len(key)
    return dict(bits=bits, max_err=float(err.max()), mean_err=float(err.mean()),
                degenerate_faces=float(degenerate), merged_vertices=float(merged))


# ---------------------------------------------------------------- orderings
def sort_mesh(V, F):
    """MeshGPT / MeshAnything ordering: vertices by (z, y, x); each face rotated so its lowest
    index comes first (orientation kept); faces sorted by their indices."""
    order = np.lexsort((V[:, 0], V[:, 1], V[:, 2]))
    rank = np.empty_like(order); rank[order] = np.arange(len(order))
    F2 = rank[F]
    k = np.argmin(F2, axis=1)                           # rotate: lowest index first, keep orientation
    F2 = np.stack([F2[np.arange(len(F2)), (k + j) % 3] for j in range(3)], 1)
    F2 = F2[np.lexsort((F2[:, 2], F2[:, 1], F2[:, 0]))]
    return V[order], F2


def naive_tokens(F):
    return 9 * len(F)


def strip_tokens(F):
    """Greedy edge-adjacent walk; shared-edge face = 1 edge token + 3 coordinates,
    restart = 1 + 9 tokens (EdgeRunner-like, without its exact traversal rules)."""
    edge_faces = defaultdict(list)
    for i, f in enumerate(F):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            edge_faces[(min(a, b), max(a, b))].append(i)
    seen = np.zeros(len(F), bool)
    tokens, restarts, cur = 0, 0, None
    seq = []                                           # written vertices, None = restart token
    nxt = 0
    for _ in range(len(F)):
        cand = None
        if cur is not None:
            f = F[cur]
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                for j in edge_faces[(min(a, b), max(a, b))]:
                    if not seen[j]:
                        cand = j; break
                if cand is not None:
                    break
        if cand is None:
            while seen[nxt]:
                nxt += 1
            cand = nxt; tokens += 10; restarts += 1
            seq.append(None); seq.extend(F[cand])
        else:
            tokens += 4                                 # 1 token: which edge of the previous face
            seq.append("E"); seq.append(next(v for v in F[cand] if v not in F[cur]))
        seen[cand] = True; cur = cand
    return tokens, restarts, seq


def block_tokens(seq, Vq, block):
    """Each vertex as (block, offset); the block token is skipped when it repeats."""
    toks, last = 0, None
    for v in seq:
        if v is None:
            toks += 1; last = None; continue
        if isinstance(v, str):                          # edge-choice token
            toks += 1; continue
        b = tuple(Vq[v] // block)
        if b != last:
            toks += 1; last = b
        toks += 1
    return toks


def patches(F, n_v):
    """BPT-style traversal. Returns a list of (centre, [ring vertices]) chains."""
    vf = [[] for _ in range(n_v)]
    for i, f in enumerate(F):
        for v in f:
            vf[v].append(i)
    alive = np.zeros(len(F), bool); alive[:] = True
    deg = np.array([len(x) for x in vf])
    out = []
    while alive.any():
        c = int(np.argmax(deg))
        fs = [i for i in vf[c] if alive[i]]
        # edges opposite the centre: (a, b) for each face (c, a, b)
        opp = {}
        for i in fs:
            f = list(F[i]); k = f.index(c)
            a, b = f[(k + 1) % 3], f[(k + 2) % 3]
            opp[a] = (b, i)
        starts = set(opp) - {b for b, _ in opp.values()}
        used = set()
        def walk(a):
            chain = [a]
            while a in opp and opp[a][1] not in used:
                b, i = opp[a]; used.add(i); chain.append(b); a = b
            return chain
        for s in sorted(starts):
            out.append((c, walk(s)))
        for a in sorted(opp):                           # closed fans (no start vertex)
            if opp[a][1] not in used:
                out.append((c, walk(a)))
        for i in fs:
            alive[i] = False
            for v in F[i]:
                deg[v] -= 1
    return out


def patch_tokens(F, n_v, Vq=None, block=None):
    P = patches(F, n_v)
    seq = []
    for c, chain in P:
        seq.append(None)                                # separator
        seq.extend([c] + chain)
    n_vert = sum(1 for s in seq if s is not None)
    if Vq is None:
        return 3 * n_vert + len(P), len(P)
    return block_tokens(seq, Vq, block), len(P)


def analyse(name, m, bits=9, block=32):
    V = normalise(m)
    Vs, Fs = sort_mesh(V, m.faces)
    q = quantise(Vs, bits)
    n_f = len(Fs)
    naive = naive_tokens(Fs)
    strip, restarts, sseq = strip_tokens(Fs)
    sblock = block_tokens(sseq, q, block)
    patch, n_patch = patch_tokens(Fs, len(Vs))
    pblock, _ = patch_tokens(Fs, len(Vs), q, block)
    r = dict(name=name, faces=int(n_f), vertices=int(len(Vs)),
             naive=naive, strip=strip, strip_restarts=restarts, strip_block=sblock,
             patch=patch, patches=n_patch, patch_block=pblock)
    for k in ("naive", "strip", "strip_block", "patch", "patch_block"):
        r[k + "_per_face"] = r[k] / n_f
        r[k + "_ratio"] = r[k] / naive
    return r


# ---------------------------------------------------------------- check / run
def check():
    t = time.time()
    # a single fan: hexagon around a centre -> one patch, 1 + 6 vertices
    V = np.array([[0, 0, 0]] + [[np.cos(a), np.sin(a), 0] for a in np.linspace(0, 2 * np.pi, 7)[:-1]])
    F = np.array([[0, 1 + i, 1 + (i + 1) % 6] for i in range(6)])
    P = patches(F, len(V))
    assert len(P) == 1 and P[0][0] == 0 and len(P[0][1]) == 7, P   # closed ring repeats start
    # every face of a closed mesh is covered exactly once by the patch chains
    m = blob(2)
    Vs, Fs = sort_mesh(normalise(m), m.faces)
    covered = 0
    for c, chain in patches(Fs, len(Vs)):
        covered += len(chain) - 1
    assert covered == len(Fs), (covered, len(Fs))
    # strip walk visits each face once: tokens = 3 * shared + 10 * restarts
    tok, rs, _ = strip_tokens(Fs)
    assert tok == 4 * (len(Fs) - rs) + 10 * rs
    # quantisation error bounded by half the cell diagonal
    s = quant_stats(m, 7)
    assert s["max_err"] <= np.sqrt(3) / 2 / 128 + 1e-12
    print("check ok in %.2fs" % (time.time() - t))


def run():
    os.makedirs(OUT, exist_ok=True)
    t = time.time()
    dense = blob(6)                                      # ~82k faces, like an extracted iso-surface
    meshes = [("chair (8 boxes)", chair()),
              ("blob 500", decimate(dense, 500)),
              ("blob 2k", decimate(dense, 2000)),
              ("blob 8k", decimate(dense, 8000)),
              ("blob 30k", decimate(dense, 30000)),
              ("dense blob", dense)]
    res = dict(tokens=[], quant=[])
    for name, m in meshes:
        r = analyse(name, m)
        res["tokens"].append(r)
        print("%-16s F=%6d  naive %.2f  strip %.2f  strip+block %.2f  patch %.2f  patch+block %.2f tok/face  (restarts %d, patches %d)" % (
            name, r["faces"], r["naive_per_face"], r["strip_per_face"], r["strip_block_per_face"], r["patch_per_face"],
            r["patch_block_per_face"], r["strip_restarts"], r["patches"]))
    for name, m in meshes[1:4]:
        for bits in (6, 7, 8, 9, 10):
            s = quant_stats(m, bits); s["name"] = name
            res["quant"].append(s)
            print("%-10s %2d bits  max err %.4f  degenerate %.3f  merged %.3f" % (
                name, bits, s["max_err"], s["degenerate_faces"], s["merged_vertices"]))
    json.dump(res, open(os.path.join(OUT, "mesh_tokens.json"), "w"), indent=1)
    print("done in %.1fs" % (time.time() - t))


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
