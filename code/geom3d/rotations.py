"""Rotation representations and conversions (PyTorch, batched, differentiable).

Conventions used throughout the blog post /3d-basics/:
  * column vectors, right-handed frames: a rotation acts as  x' = R @ x
  * quaternion q = (w, x, y, z), Hamilton product, unit norm; q and -q are the same rotation
  * Euler angles (yaw, pitch, roll) in the intrinsic Z-Y'-X'' order:  R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
  * axis-angle as a rotation vector  r = theta * axis  (|r| = theta, in radians)
  * 6D representation (Zhou et al. 2019) = the first two COLUMNS of R, concatenated: (r1, r2)
All functions take tensors with arbitrary leading batch dims: (..., 3), (..., 4), (..., 3, 3), (..., 6).
"""
import math

import torch
import torch.nn.functional as F


# ------------------------------------------------------------------ helpers
def skew(v):
    """[v]_x such that skew(v) @ u == cross(v, u).  (..., 3) -> (..., 3, 3)"""
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*v.shape[:-1], 3, 3)


def is_rotation(R, tol=1e-5):
    I = torch.eye(3, dtype=R.dtype, device=R.device)
    ortho = (R.transpose(-1, -2) @ R - I).abs().amax() < tol
    return bool(ortho) and bool(((torch.linalg.det(R) - 1).abs() < tol).all())


def geodesic_angle(R1, R2):
    """Angle (radians) of the relative rotation R1^T R2, in [0, pi]."""
    tr = (R1.transpose(-1, -2) @ R2).diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.acos(((tr - 1) / 2).clamp(-1.0, 1.0))


def random_rotation(n, generator=None, dtype=torch.float64):
    """Uniformly distributed rotations: normalize a 4D Gaussian to a unit quaternion."""
    q = torch.randn(n, 4, generator=generator, dtype=dtype)
    return quat_to_matrix(F.normalize(q, dim=-1))


# ------------------------------------------------------------------ axis-angle (rotation vector)
def axis_angle_to_matrix(r):
    """Rodrigues: R = I + sin(t) K + (1 - cos(t)) K^2, K = skew(axis).  (..., 3) -> (..., 3, 3)"""
    theta = r.norm(dim=-1, keepdim=True)[..., None]              # (..., 1, 1)
    K = skew(r)                                                  # = theta * skew(axis)
    small = theta < 1e-6
    t = torch.where(small, torch.ones_like(theta), theta)
    a = torch.where(small, 1 - theta ** 2 / 6, torch.sin(t) / t)             # sin(t)/t
    b = torch.where(small, 0.5 - theta ** 2 / 24, (1 - torch.cos(t)) / t ** 2)  # (1-cos t)/t^2
    I = torch.eye(3, dtype=r.dtype, device=r.device).expand(K.shape)
    return I + a * K + b * (K @ K)


def matrix_to_axis_angle(R):
    """Log map. Goes through the quaternion, which is stable for every angle including pi."""
    return quat_to_axis_angle(matrix_to_quat(R))


# ------------------------------------------------------------------ quaternions
def quat_mul(p, q):
    """Hamilton product p * q, both (w, x, y, z)."""
    pw, pv = p[..., :1], p[..., 1:]
    qw, qv = q[..., :1], q[..., 1:]
    w = pw * qw - (pv * qv).sum(-1, keepdim=True)
    v = pw * qv + qw * pv + torch.cross(pv, qv, dim=-1)
    return torch.cat([w, v], -1)


def quat_conj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def quat_rotate(q, v):
    """Rotate vector v by unit quaternion q:  q * (0, v) * q^-1."""
    p = torch.cat([torch.zeros_like(v[..., :1]), v], -1)
    return quat_mul(quat_mul(q, p), quat_conj(q))[..., 1:]


def axis_angle_to_quat(r):
    theta = r.norm(dim=-1, keepdim=True)
    half = theta / 2
    k = torch.where(theta < 1e-6, 0.5 - theta ** 2 / 48, torch.sin(half) / theta.clamp_min(1e-12))
    return torch.cat([torch.cos(half), k * r], -1)


def quat_to_axis_angle(q):
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)              # pick the w >= 0 cover: angle in [0, pi]
    s = q[..., 1:].norm(dim=-1, keepdim=True)                    # = sin(theta/2)
    theta = 2 * torch.atan2(s, q[..., :1])
    k = torch.where(s < 1e-6, 2 + theta ** 2 / 12, theta / s.clamp_min(1e-12))
    return k * q[..., 1:]


def quat_to_matrix(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return R.reshape(*q.shape[:-1], 3, 3)


def matrix_to_quat(R):
    """Shepperd's method: pick the largest of 4w^2, 4x^2, 4y^2, 4z^2 to avoid dividing by ~0."""
    m = R
    tr = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    cands = torch.stack([
        torch.stack([1 + tr, m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1),
        torch.stack([m[..., 2, 1] - m[..., 1, 2], 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
                     m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0]], -1),
        torch.stack([m[..., 0, 2] - m[..., 2, 0], m[..., 0, 1] + m[..., 1, 0],
                     1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], m[..., 1, 2] + m[..., 2, 1]], -1),
        torch.stack([m[..., 1, 0] - m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0],
                     m[..., 1, 2] + m[..., 2, 1], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1),
    ], -2)                                                       # (..., 4, 4): row i = 4 * q_i * q
    diag = torch.stack([1 + tr, 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
                        1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
                        1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1)
    best = diag.argmax(-1)
    q = torch.gather(cands, -2, best[..., None, None].expand(*best.shape, 1, 4)).squeeze(-2)
    q = F.normalize(q, dim=-1)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)            # canonical: w >= 0


def slerp(q0, q1, t):
    """Spherical linear interpolation between unit quaternions, t in [0, 1] (shape (...,) or scalar)."""
    t = torch.as_tensor(t, dtype=q0.dtype)[..., None]
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)                           # take the short way round
    dot = dot.abs().clamp(max=1.0)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    lin = so < 1e-6                                              # nearly equal: fall back to lerp
    a = torch.where(lin, 1 - t, torch.sin((1 - t) * omega) / so.clamp_min(1e-12))
    b = torch.where(lin, t, torch.sin(t * omega) / so.clamp_min(1e-12))
    return F.normalize(a * q0 + b * q1, dim=-1)


# ------------------------------------------------------------------ Euler angles (Z-Y'-X'')
def _rx(a):
    c, s, o, l = torch.cos(a), torch.sin(a), torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([l, o, o, o, c, -s, o, s, c], -1).reshape(*a.shape, 3, 3)


def _ry(a):
    c, s, o, l = torch.cos(a), torch.sin(a), torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([c, o, s, o, l, o, -s, o, c], -1).reshape(*a.shape, 3, 3)


def _rz(a):
    c, s, o, l = torch.cos(a), torch.sin(a), torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([c, -s, o, s, c, o, o, o, l], -1).reshape(*a.shape, 3, 3)


def euler_to_matrix(e):
    """e = (yaw, pitch, roll):  R = Rz(yaw) Ry(pitch) Rx(roll)."""
    yaw, pitch, roll = e.unbind(-1)
    return _rz(yaw) @ _ry(pitch) @ _rx(roll)


def matrix_to_euler(R):
    """Inverse of euler_to_matrix. pitch in [-pi/2, pi/2]; at pitch = +-pi/2 (gimbal lock) roll is set to 0."""
    pitch = torch.asin((-R[..., 2, 0]).clamp(-1.0, 1.0))
    lock = (R[..., 2, 0].abs() > 1 - 1e-9)
    yaw = torch.where(lock, torch.atan2(-R[..., 0, 1], R[..., 1, 1]), torch.atan2(R[..., 1, 0], R[..., 0, 0]))
    roll = torch.where(lock, torch.zeros_like(pitch), torch.atan2(R[..., 2, 1], R[..., 2, 2]))
    return torch.stack([yaw, pitch, roll], -1)


# ------------------------------------------------------------------ 6D and 9D (for neural networks)
def rot6d_to_matrix(x):
    """Gram-Schmidt on two 3-vectors -> the columns of a rotation matrix (Zhou et al. 2019)."""
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], -1)                          # columns


def matrix_to_rot6d(R):
    return torch.cat([R[..., :, 0], R[..., :, 1]], -1)


def svd_to_matrix(x):
    """9D -> nearest rotation in Frobenius norm (special orthogonal Procrustes; Levinson et al. 2020)."""
    M = x.reshape(*x.shape[:-1], 3, 3)
    U, _, Vh = torch.linalg.svd(M)
    d = torch.linalg.det(U @ Vh)
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    return U @ D @ Vh


# ------------------------------------------------------------------ rigid transforms (SE(3))
def make_transform(R, t):
    """4x4 homogeneous matrix [[R, t], [0, 1]]."""
    T = torch.zeros(*R.shape[:-2], 4, 4, dtype=R.dtype, device=R.device)
    T[..., :3, :3], T[..., :3, 3], T[..., 3, 3] = R, t, 1.0
    return T


def invert_transform(T):
    """[[R, t], [0, 1]]^-1 = [[R^T, -R^T t], [0, 1]] (cheaper and more exact than a general inverse)."""
    R, t = T[..., :3, :3], T[..., :3, 3]
    Rt = R.transpose(-1, -2)
    return make_transform(Rt, -(Rt @ t[..., None])[..., 0])


def apply_transform(T, x):
    """x (..., N, 3) -> T applied to every point."""
    return x @ T[..., :3, :3].transpose(-1, -2) + T[..., None, :3, 3]


if __name__ == "__main__":
    print(math.degrees(geodesic_angle(torch.eye(3, dtype=torch.float64),
                                      axis_angle_to_matrix(torch.tensor([0., 0., math.pi / 2],
                                                                        dtype=torch.float64))).item()))
