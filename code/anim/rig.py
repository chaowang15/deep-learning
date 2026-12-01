"""Skeleton, forward kinematics and rotation helpers (NumPy).

Conventions are the same as /3d-basics/ and code/geom3d/rotations.py:
  * column vectors, right-handed frames, a rotation acts as x' = R @ x
  * 4x4 homogeneous transforms T = [[R, t], [0, 1]]
  * quaternions q = (w, x, y, z), Hamilton product
Arrays may have leading batch dims: (..., 3), (..., 4), (..., 3, 3), (..., 4, 4).

Naming (see the post, section 1):
  L[j]  local transform of joint j: joint frame -> parent joint frame
  G[j]  global transform of joint j: joint frame -> model space,  G[j] = G[parent] @ L[j]
  B[j]  G[j] in the bind pose;  M[j] = G[j] @ inv(B[j]) is the skinning matrix
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")                 # tiny arrays: one BLAS thread is fastest
import numpy as np  # noqa: E402


# ------------------------------------------------------------------ rotations
def skew(v):
    x, y, z = np.moveaxis(np.asarray(v, float), -1, 0)
    o = np.zeros_like(x)
    return np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*np.shape(x), 3, 3)


def axis_angle(axis, angle):
    """Rotation about a unit axis by angle (radians): Rodrigues, R = I + sin K + (1 - cos) K^2."""
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    K = skew(axis)
    a = np.asarray(angle, float)[..., None, None]
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def rot_x(a):
    return axis_angle([1, 0, 0], a)


def rot_y(a):
    return axis_angle([0, 1, 0], a)


def rot_z(a):
    return axis_angle([0, 0, 1], a)


def quat_mul(p, q):
    pw, pv, qw, qv = p[..., :1], p[..., 1:], q[..., :1], q[..., 1:]
    w = pw * qw - (pv * qv).sum(-1, keepdims=True)
    v = pw * qv + qw * pv + np.cross(pv, qv)
    return np.concatenate([w, v], -1)


def quat_conj(q):
    return np.concatenate([q[..., :1], -q[..., 1:]], -1)


def quat_to_matrix(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return R.reshape(*q.shape[:-1], 3, 3)


def matrix_to_quat(R):
    """Shepperd's method (largest of 4w^2, 4x^2, 4y^2, 4z^2 as the divisor); returns w >= 0."""
    R = np.asarray(R, float)
    m = R.reshape(-1, 3, 3)
    out = np.empty((len(m), 4))
    for i, a in enumerate(m):
        tr = a[0, 0] + a[1, 1] + a[2, 2]
        d = [1 + tr, 1 + a[0, 0] - a[1, 1] - a[2, 2], 1 - a[0, 0] + a[1, 1] - a[2, 2],
             1 - a[0, 0] - a[1, 1] + a[2, 2]]
        k = int(np.argmax(d))
        if k == 0:
            q = [d[0], a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1]]
        elif k == 1:
            q = [a[2, 1] - a[1, 2], d[1], a[0, 1] + a[1, 0], a[0, 2] + a[2, 0]]
        elif k == 2:
            q = [a[0, 2] - a[2, 0], a[0, 1] + a[1, 0], d[2], a[1, 2] + a[2, 1]]
        else:
            q = [a[1, 0] - a[0, 1], a[0, 2] + a[2, 0], a[1, 2] + a[2, 1], d[3]]
        q = np.array(q) / np.linalg.norm(q)
        out[i] = q if q[0] >= 0 else -q
    return out.reshape(*R.shape[:-2], 4)


def slerp(q0, q1, t):
    """Spherical linear interpolation of unit quaternions (same as geom3d.rotations.slerp)."""
    t = np.asarray(t, float)[..., None]
    dot = (q0 * q1).sum(-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.clip(np.abs(dot), 0, 1)
    om = np.arccos(dot)
    so = np.sin(om)
    lin = so < 1e-6
    a = np.where(lin, 1 - t, np.sin((1 - t) * om) / np.maximum(so, 1e-12))
    b = np.where(lin, t, np.sin(t * om) / np.maximum(so, 1e-12))
    q = a * q0 + b * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def rotation_angle(R):
    """Angle (radians) of a rotation matrix, from trace = 1 + 2 cos(theta)."""
    tr = np.trace(R, axis1=-2, axis2=-1)
    return np.arccos(np.clip((tr - 1) / 2, -1, 1))


# ------------------------------------------------------------------ rigid transforms
def make_T(R=None, t=None):
    R = np.eye(3) if R is None else np.asarray(R, float)
    t = np.zeros(R.shape[:-2] + (3,)) if t is None else np.asarray(t, float)
    shape = np.broadcast_shapes(R.shape[:-2], t.shape[:-1])
    T = np.zeros(shape + (4, 4))
    T[..., :3, :3], T[..., :3, 3], T[..., 3, 3] = R, t, 1.0
    return T


def inv_T(T):
    R, t = T[..., :3, :3], T[..., :3, 3]
    Rt = np.swapaxes(R, -1, -2)
    return make_T(Rt, -(Rt @ t[..., None])[..., 0])


def apply_T(T, x):
    """T (..., 4, 4) applied to points x (..., N, 3)."""
    return x @ np.swapaxes(T[..., :3, :3], -1, -2) + T[..., None, :3, 3]


# ------------------------------------------------------------------ skeleton
class Skeleton:
    """A joint hierarchy. parents[j] < j (topological order), parents[root] = -1.
    offsets[j]: position of joint j in its parent's frame in the bind pose (bone vector).
    rest_rot[j]: rotation of joint j's frame relative to its parent in the bind pose."""

    def __init__(self, names, parents, offsets, rest_rot=None):
        self.names = list(names)
        self.parents = np.asarray(parents)
        self.offsets = np.asarray(offsets, float)
        n = len(self.names)
        self.rest_rot = np.tile(np.eye(3), (n, 1, 1)) if rest_rot is None else np.asarray(rest_rot)
        assert all(p < j for j, p in enumerate(self.parents)), "parents must come first"

    def __len__(self):
        return len(self.names)

    def index(self, name):
        return self.names.index(name)

    def local_transforms(self, rot, root_t=None):
        """rot (..., J, 3, 3): each joint's rotation ON TOP OF its bind-pose rotation.
        L[j] = [rest_rot[j] @ rot[j], offsets[j]]; root_t moves the root."""
        R = self.rest_rot @ rot
        t = np.broadcast_to(self.offsets, R.shape[:-2] + (3,)).copy()
        if root_t is not None:
            t[..., 0, :] = t[..., 0, :] + root_t
        return make_T(R, t)

    def fk(self, rot=None, root_t=None):
        """Forward kinematics, eq. (2) of the post: G[j] = G[parent(j)] @ L[j]."""
        if rot is None:
            rot = np.tile(np.eye(3), (len(self), 1, 1))
        L = self.local_transforms(rot, root_t)
        G = np.empty_like(L)
        for j, p in enumerate(self.parents):
            G[..., j, :, :] = L[..., j, :, :] if p < 0 else G[..., p, :, :] @ L[..., j, :, :]
        return G

    def bind(self):
        """Bind-pose global transforms B[j] (all extra rotations = identity)."""
        return self.fk()


def joint_positions(G):
    return G[..., :3, 3]
