"""Numerical checks for rotations.py and camera.py (a few seconds on CPU). Writes ../../assets/3d-basics/checks.json"""
import json
import math
import os

import torch

from camera import intrinsics, look_at, opengl_to_opencv, pixel_rays, project
from rotations import (axis_angle_to_matrix, axis_angle_to_quat, euler_to_matrix, geodesic_angle,
                       is_rotation, matrix_to_axis_angle, matrix_to_euler, matrix_to_quat,
                       matrix_to_rot6d, quat_mul, quat_rotate, quat_to_matrix, random_rotation,
                       rot6d_to_matrix, skew, slerp, svd_to_matrix)

torch.manual_seed(0)
deg = math.degrees
out = {}
R = random_rotation(10000)

# 1. round trips
err = lambda A, B: (A - B).abs().max().item()
out["roundtrip"] = {
    "quaternion": err(quat_to_matrix(matrix_to_quat(R)), R),
    "axis_angle": err(axis_angle_to_matrix(matrix_to_axis_angle(R)), R),
    "euler": err(euler_to_matrix(matrix_to_euler(R)), R),
    "rot6d": err(rot6d_to_matrix(matrix_to_rot6d(R)), R),
    "svd9d": err(svd_to_matrix(R.reshape(-1, 9)), R),
}
print("1. round trip max |dR|:", {k: f"{v:.1e}" for k, v in out["roundtrip"].items()})

# 2. Rodrigues == matrix exponential of the skew matrix;  near-pi angles
r = torch.randn(1000, 3, dtype=torch.float64) * 1.5
out["rodrigues_vs_expm"] = err(axis_angle_to_matrix(r), torch.linalg.matrix_exp(skew(r)))
r_pi = torch.nn.functional.normalize(torch.randn(1000, 3, dtype=torch.float64), dim=-1) * (math.pi - 1e-7)
out["log_near_pi"] = err(axis_angle_to_matrix(matrix_to_axis_angle(axis_angle_to_matrix(r_pi))),
                         axis_angle_to_matrix(r_pi))
print(f"2. Rodrigues vs expm {out['rodrigues_vs_expm']:.1e};  log/exp near 180 deg {out['log_near_pi']:.1e}")

# 3. quaternion algebra agrees with matrices
q1, q2 = matrix_to_quat(R[:500]), matrix_to_quat(R[500:1000])
v = torch.randn(500, 3, dtype=torch.float64)
out["quat_rotate_vs_matrix"] = err(quat_rotate(q1, v), (R[:500] @ v[..., None])[..., 0])
out["quat_mul_vs_matmul"] = err(quat_to_matrix(quat_mul(q1, q2)), R[:500] @ R[500:1000])
out["q_and_minus_q"] = err(quat_to_matrix(q1), quat_to_matrix(-q1))
print(f"3. q v q* vs R v {out['quat_rotate_vs_matrix']:.1e};  q1 q2 vs R1 R2 {out['quat_mul_vs_matmul']:.1e};"
      f"  R(q) vs R(-q) {out['q_and_minus_q']:.1e}")

# 4. gimbal lock: at pitch = 90 deg only yaw - roll matters
e = torch.tensor([[30., 90., 10.], [40., 90., 20.], [50., 90., 30.]], dtype=torch.float64).deg2rad()
Rg = euler_to_matrix(e)
out["gimbal_same_matrix"] = err(Rg[0], Rg[1])
d_roll = torch.tensor([[0., 0., 1e-3]], dtype=torch.float64)
d_yaw = torch.tensor([[1e-3, 0., 0.]], dtype=torch.float64)
eg = torch.tensor([[0.3, math.pi / 2, 0.1]], dtype=torch.float64)
dR_roll = euler_to_matrix(eg + d_roll) - euler_to_matrix(eg)
dR_yaw = euler_to_matrix(eg - d_yaw) - euler_to_matrix(eg)
out["gimbal_droll_equals_minus_dyaw"] = err(dR_roll, dR_yaw)
print(f"4. gimbal lock: (30,90,10) vs (40,90,20) |dR| = {out['gimbal_same_matrix']:.1e};"
      f"  +roll same as -yaw: {out['gimbal_droll_equals_minus_dyaw']:.1e}")

# 5. Euler / quaternion discontinuity: two rotations 0.2 deg apart, far apart in parameters
a = torch.tensor([[math.radians(179.9), 0.2, 0.1], [math.radians(-179.9), 0.2, 0.1]], dtype=torch.float64)
Ra = euler_to_matrix(a)
out["euler_jump"] = {"angle_deg": deg(geodesic_angle(Ra[0], Ra[1]).item()),
                     "yaw_values_deg": [round(deg(x), 1) for x in matrix_to_euler(Ra)[:, 0].tolist()]}
qa = matrix_to_quat(axis_angle_to_matrix(torch.tensor([[0, 0, math.pi - 1e-3], [0, 0, -(math.pi - 1e-3)]],
                                                      dtype=torch.float64)))
out["quat_jump"] = {"angle_deg": deg(geodesic_angle(quat_to_matrix(qa[0]), quat_to_matrix(qa[1])).item()),
                    "q": [[round(x, 4) for x in row] for row in qa.tolist()]}
print("5. 0.2 deg apart, Euler yaw:", out["euler_jump"]["yaw_values_deg"],
      "| 0.11 deg apart, canonical quats:", out["quat_jump"]["q"])

# 6. slerp has constant angular speed; averaging matrices does not even give a rotation
qa, qb = axis_angle_to_quat(torch.tensor([0., 0., 0.], dtype=torch.float64)), \
    axis_angle_to_quat(torch.tensor([0., 0., math.radians(160)], dtype=torch.float64))
ts = torch.linspace(0, 1, 5, dtype=torch.float64)
qs = torch.stack([slerp(qa, qb, t) for t in ts])
ang_slerp = [round(deg(geodesic_angle(quat_to_matrix(qa), quat_to_matrix(q)).item()), 1) for q in qs]
Ra_, Rb_ = quat_to_matrix(qa), quat_to_matrix(qb)
mid = 0.5 * Ra_ + 0.5 * Rb_
out["slerp_angles_deg"] = ang_slerp
out["lerp_matrix_mid"] = {"det": torch.linalg.det(mid).item(), "is_rotation": is_rotation(mid)}
print(f"6. slerp angles {ang_slerp};  0.5 R_a + 0.5 R_b: det {out['lerp_matrix_mid']['det']:.3f}, "
      f"rotation? {out['lerp_matrix_mid']['is_rotation']}")

# 7. camera: project points, cast rays through those pixels, the rays pass through the points
K = intrinsics(64, 48, 60)
c2w = look_at(eye=(3.0, -2.0, 1.5), target=(0.0, 0.0, 0.0))
X = torch.rand(200, 3, dtype=torch.float64) - 0.5
uv, z = project(K, c2w, X)
d_cam = torch.cat([(uv - K[:2, 2]) / K[0, 0], torch.ones(200, 1, dtype=torch.float64)], -1)
d = torch.nn.functional.normalize(d_cam @ c2w[:3, :3].T, dim=-1)
o = c2w[:3, 3]
t_hit = ((X - o) * d).sum(-1, keepdim=True)
out["ray_through_projected_point"] = err(o + t_hit * d, X)
o_all, d_all = pixel_rays(K, c2w, 64, 48)
center = d_all[24, 32]                      # pixel (32.5, 24.5): half a pixel off the optical axis
out["center_ray_angle_deg"] = deg(torch.acos((center @ c2w[:3, 2]).clamp(max=1)).item())
gl = opengl_to_opencv(opengl_to_opencv(c2w))
out["opengl_flip_twice"] = err(gl, c2w)
print(f"7. ray through projected point {out['ray_through_projected_point']:.1e}; center ray vs optical axis "
      f"{out['center_ray_angle_deg']:.2f} deg; GL<->CV twice {out['opengl_flip_twice']:.1e}")

os.makedirs("../../assets/3d-basics", exist_ok=True)
json.dump(out, open("../../assets/3d-basics/checks.json", "w"), indent=1)
