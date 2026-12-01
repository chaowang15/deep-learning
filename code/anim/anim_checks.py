"""Numerical checks for code/anim (well under a second). Prints one line per check."""
import numpy as np

from bvh import SAMPLE, bvh_fk, parse_bvh
from curves import bezier, hermite
from ik import fabrik_step, fk2d, jacobian2d, two_bone_ik
from rig import (Skeleton, axis_angle, inv_T, make_T, matrix_to_quat, quat_to_matrix, rot_x,
                 rot_z)
from skinning import cylinder, dq_from_T, dq_to_T, dqs, lbs, lbs_normals, smoothstep_weights

rng = np.random.default_rng(0)

# 1. the worked example of the background: 2D arm, elbow at (2, 0) bends 90 deg
arm = Skeleton(["upper", "fore"], [-1, 0], [[0, 0, 0], [2, 0, 0]])
M = arm.fk(np.stack([np.eye(3), rot_z(np.pi / 2)])) @ inv_T(arm.bind())
v, w = np.array([[2.0, 0.5, 0.0]]), np.array([[0.5, 0.5]])
p_lbs, p_dqs = lbs(v, w, M)[0], dqs(v, w, M)[0]
assert np.allclose(p_lbs, [1.75, 0.25, 0]) and np.allclose(p_dqs, [2 - 0.5 ** 1.5, 0.5 ** 1.5, 0])
print("1. LBS", p_lbs.round(4), " DQS", p_dqs.round(4),
      " distance to the elbow", np.linalg.norm(p_lbs - [2, 0, 0]).round(4), "vs 0.5")

# 2. quaternion conventions agree with code/geom3d/rotations.py (w, x, y, z)
q = rng.normal(size=(100, 4))
q /= np.linalg.norm(q, axis=1, keepdims=True)
R = quat_to_matrix(q)
q2 = matrix_to_quat(R)
assert np.allclose(np.abs((q * q2).sum(1)), 1)
try:
    import sys
    import torch
    sys.path.insert(0, "../geom3d")
    from rotations import quat_to_matrix as qm_torch
    d = np.abs(qm_torch(torch.tensor(q)).numpy() - R).max()
    assert d < 1e-12
    print(f"2. quaternion -> matrix matches geom3d/rotations.py: max diff {d:.1e}")
except ImportError:
    print("2. (torch not installed: skipped the comparison with geom3d)")

# 3. LBS: bind pose is the identity; one-hot weights move rigidly with their bone
V, F, (NL, NA) = cylinder()
W = smoothstep_weights(V[:, 0], [2.0], 1.0)
assert np.allclose(lbs(V, W, np.stack([np.eye(4)] * 2)), V)
M = arm.fk(np.stack([rot_x(0.3), axis_angle([0, 1, 1], 1.1)])) @ inv_T(arm.bind())
one = np.eye(2)[(V[:, 0] > 2).astype(int)]
rigid = np.where(V[:, :1] > 2, V @ M[1, :3, :3].T + M[1, :3, 3], V @ M[0, :3, :3].T + M[0, :3, 3])
assert np.allclose(lbs(V, one, M), rigid) and np.allclose(dqs(V, one, M), rigid)
print("3. bind pose -> identity; one-hot weights -> rigid (LBS and DQS)")

# 4. dual quaternion round trip
T = make_T(axis_angle(rng.normal(size=(50, 3)), rng.uniform(0, 3, 50)), rng.normal(size=(50, 3)))
err = np.abs(dq_to_T(*dq_from_T(T)) - T).max()
assert err < 1e-12
print(f"4. rigid transform -> dual quaternion -> rigid transform: max diff {err:.1e}")

# 5. candy wrapper: 180 deg twist, the w = 0.5 ring collapses under LBS, not under DQS
M = arm.fk(np.stack([np.eye(3), rot_x(np.pi)])) @ inv_T(arm.bind())
mid = slice((NL - 1) // 2 * NA, ((NL - 1) // 2 + 1) * NA)
r_lbs = np.linalg.norm(lbs(V, W, M)[mid, 1:], axis=1).max()
r_dqs = np.linalg.norm(dqs(V, W, M)[mid, 1:], axis=1).min()
assert r_lbs < 1e-12 and abs(r_dqs - 0.5) < 1e-12
print(f"5. 180 deg twist, joint ring radius: LBS {r_lbs:.1e}, DQS {r_dqs:.3f} (rest 0.5)")

# 6. normals: inverse transpose keeps them perpendicular to the surface even under scaling
A = make_T(np.diag([3.0, 1.0, 1.0]))[None]
tang, nrm = np.array([[1.0, -1.0, 0]]), np.array([[1.0, 1.0, 0]]) / np.sqrt(2)
n_new = lbs_normals(nrm, np.ones((1, 1)), A)
assert abs(((tang @ A[0, :3, :3].T) * n_new).sum()) < 1e-12
assert abs(((tang @ A[0, :3, :3].T) * (nrm @ A[0, :3, :3].T)).sum()) > 0.1
print("6. inverse-transpose normal stays perpendicular; transforming it like a point does not")

# 7. Jacobian of the planar chain vs finite differences
th, l = rng.normal(size=4), np.ones(4)
num = np.stack([(fk2d(th + 1e-6 * e, l)[-1] - fk2d(th - 1e-6 * e, l)[-1]) / 2e-6
                for e in np.eye(4)], 1)
assert np.abs(num - jacobian2d(th, l)).max() < 1e-8
print(f"7. Jacobian vs finite differences: max diff {np.abs(num - jacobian2d(th, l)).max():.1e}")

# 8. two-bone IK: reaches the target, keeps bone lengths, knee lies in the pole plane
root, tgt, pole = np.zeros(3), np.array([0.3, -0.7, 0.2]), np.array([1.0, -0.4, 0])
mid_p, end = two_bone_ik(root, tgt, 0.45, 0.45, pole)
n = np.cross(tgt - root, pole - root)
assert np.allclose(end, tgt) and np.isclose(np.linalg.norm(mid_p - root), 0.45)
assert np.isclose(np.linalg.norm(end - mid_p), 0.45) and abs(n @ (mid_p - root)) < 1e-12
assert (mid_p - root) @ (pole - root) > 0
print("8. two-bone IK: end on target, lengths kept, knee in the root-target-pole plane")

# 9. FABRIK keeps every link length and the root
p = fk2d(th, l)
p2 = fabrik_step(p, l, np.array([1.0, 2.0]))
assert np.allclose(np.linalg.norm(np.diff(p2, axis=0), axis=1), l) and np.allclose(p2[0], 0)
print("9. FABRIK: link lengths and root preserved")

# 10. BVH: frame 1 of the sample (thigh +30 deg, knee -60 deg about z)
P = bvh_fk(parse_bvh(SAMPLE))
assert np.allclose(P[1, 2], [2, 8 - 4 * np.cos(np.pi / 6), 0])
assert np.allclose(P[1, 3], [0, 8 - 8 * np.cos(np.pi / 6), 0])
print("10. BVH sample frame 1: knee", P[1, 2].round(3), "foot", P[1, 3].round(3))

# 11. a cubic Bezier is a Hermite curve with slopes 3 (p1 - p0) and 3 (p3 - p2)
s = np.linspace(0, 1, 11)
assert np.allclose(bezier(0, 0.2, 0.9, 1, s), hermite(0, 1, 0.6, 0.3, s))
print("11. Bezier == Hermite with tangents 3 (p1 - p0), 3 (p3 - p2)")
print("all checks passed")
