"""Linear blend skinning, dual quaternion skinning and a test mesh (NumPy).

V (N, 3) rest/bind-pose vertices, W (N, J) skin weights (rows sum to 1),
M (J, 4, 4) skinning matrices M[j] = G[j] @ inv(B[j]).
"""
import numpy as np

from rig import matrix_to_quat, quat_conj, quat_mul, quat_to_matrix, make_T


# ------------------------------------------------------------------ LBS
def lbs(V, W, M):
    """Eq. (5): v' = sum_j w_j M_j v  (blend the matrices, then apply once)."""
    A = np.einsum("nj,jab->nab", W, M)                 # (N, 4, 4) per-vertex blended matrix
    return np.einsum("nab,nb->na", A[:, :3, :3], V) + A[:, :3, 3]


def lbs_normals(Nrm, W, M):
    """Normals use the inverse transpose of the blended 3x3 part, then renormalize."""
    A = np.einsum("nj,jab->nab", W, M[:, :3, :3])
    n = np.einsum("nba,nb->na", np.linalg.inv(A), Nrm)  # inv(A)^T @ n
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


# ------------------------------------------------------------------ dual quaternions
def dq_from_T(T):
    """Unit dual quaternion (qr, qd) of a rigid transform.

    qr = rotation, qd = (0, t) qr / 2.
    """
    qr = matrix_to_quat(T[..., :3, :3])
    t = np.concatenate([np.zeros(T.shape[:-2] + (1,)), T[..., :3, 3]], -1)
    qd = 0.5 * quat_mul(t, qr)
    return qr, qd


def dq_to_T(qr, qd):
    """Normalize, then R from qr and t = 2 qd qr*  (eq. (9))."""
    n = np.linalg.norm(qr, axis=-1, keepdims=True)
    qr, qd = qr / n, qd / n
    t = 2 * quat_mul(qd, quat_conj(qr))[..., 1:]
    return make_T(quat_to_matrix(qr), t)


def dqs(V, W, M):
    """Dual quaternion skinning (Kavan et al. 2008): blend dual quaternions, normalize."""
    qr, qd = dq_from_T(M)                              # (J, 4) each
    # antipodality: q and -q are the same rotation; flip each bone's sign to agree with the
    # bone that has the largest weight on this vertex, otherwise the blend can go the long way
    piv = qr[W.argmax(1)]                              # (N, 4)
    sign = np.sign(np.einsum("nc,jc->nj", piv, qr))
    sign[sign == 0] = 1
    ws = W * sign
    br, bd = ws @ qr, ws @ qd                          # (N, 4) blended, not yet unit
    T = dq_to_T(br, bd)                                # per-vertex rigid transform
    return np.einsum("nab,nb->na", T[:, :3, :3], V) + T[:, :3, 3]


# ------------------------------------------------------------------ test mesh: a capped cylinder
def cylinder(length=4.0, radius=0.5, n_len=81, n_around=48):
    """Cylinder along +x from 0 to length. Returns V (N, 3), faces (F, 3), grid shape.
    Vertices are a (n_len, n_around) grid plus two cap centers (last two vertices)."""
    x = np.linspace(0, length, n_len)
    a = np.linspace(0, 2 * np.pi, n_around, endpoint=False)
    X, A = np.meshgrid(x, a, indexing="ij")
    V = np.stack([X, radius * np.cos(A), radius * np.sin(A)], -1).reshape(-1, 3)
    idx = np.arange(n_len * n_around).reshape(n_len, n_around)
    F = []
    for i in range(n_len - 1):
        for k in range(n_around):
            a0, a1 = idx[i, k], idx[i, (k + 1) % n_around]
            b0, b1 = idx[i + 1, k], idx[i + 1, (k + 1) % n_around]
            F += [[a0, b1, b0], [a0, a1, b1]]          # counter-clockwise seen from outside
    c0, c1 = len(V), len(V) + 1
    V = np.vstack([V, [[0, 0, 0], [length, 0, 0]]])
    for k in range(n_around):
        F.append([c0, idx[0, (k + 1) % n_around], idx[0, k]])
        F.append([c1, idx[-1, k], idx[-1, (k + 1) % n_around]])
    return V, np.array(F), (n_len, n_around)


def mesh_volume(V, F):
    """Signed volume of a closed triangle mesh (divergence theorem): sum of det(a, b, c) / 6."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6


def smoothstep_weights(x, joints, width):
    """Weights along a chain of bones: bone j covers [joints[j-1], joints[j]].
    Across each joint the weight goes from one bone to the next with a smoothstep of given width.
    Returns (N, len(joints) + 1)."""
    W = np.zeros((len(x), len(joints) + 1))
    W[:, 0] = 1
    for j, xj in enumerate(joints):
        s = np.clip((x - (xj - width / 2)) / width, 0, 1)
        s = s * s * (3 - 2 * s)                        # 0 before the joint region, 1 after
        W[:, j + 1] = W[:, j] * s
        W[:, j] = W[:, j] * (1 - s)
    return W


def distance_weights(P, seg_a, seg_b, power=4.0, k=4):
    """Inverse-distance-to-bone weights: w_j ~ 1 / d_j^power, keep the k largest, renormalize."""
    ab = seg_b - seg_a                                  # (J, 3)
    t = np.clip(np.einsum("njc,jc->nj", P[:, None] - seg_a, ab) / (ab * ab).sum(-1), 0, 1)
    d = np.linalg.norm(P[:, None] - (seg_a + t[..., None] * ab), axis=-1)
    w = 1 / np.maximum(d, 1e-6) ** power
    if k < w.shape[1]:
        drop = np.argsort(-w, 1)[:, k:]
        np.put_along_axis(w, drop, 0, 1)
    return w / w.sum(1, keepdims=True)
