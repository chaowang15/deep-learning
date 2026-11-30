"""Which rotation representation should a network output?  (Zhou et al. 2019, "On the Continuity of
Rotation Representations in Neural Networks", section 5.1, scaled down for a CPU.)

Task: a fixed random point cloud P (32 points). Input = the rotated cloud R P, flattened (96 numbers).
An MLP outputs a rotation in some representation, which is converted to a matrix R_hat; loss = ||R_hat - R||_F^2.
Test: geodesic angle between R_hat and R on 20k fresh random rotations (mean / median / 99th pct / max).

    python rot_regress.py            # all representations, ~1-2 min each on 4 CPU threads
    python rot_regress.py euler 500  # one representation, fewer steps
Writes ../../assets/3d-basics/rot_regress.json
"""
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from rotations import (axis_angle_to_matrix, euler_to_matrix, geodesic_angle, quat_to_matrix,
                       random_rotation, rot6d_to_matrix, svd_to_matrix)

REPS = {                     # name: (output dims, output -> matrix)
    "euler": (3, euler_to_matrix),
    "axis_angle": (3, axis_angle_to_matrix),
    "quaternion": (4, lambda x: quat_to_matrix(F.normalize(x, dim=-1))),
    "rot6d": (6, rot6d_to_matrix),
    "svd9d": (9, svd_to_matrix),
}


def run(rep, steps=10000, B=256, seed=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(123)
    P = torch.randn(32, 3, generator=g)                           # the fixed object
    dim, to_mat = REPS[rep]
    net = nn.Sequential(nn.Linear(96, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                        nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, dim))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    curve, t0 = [], time.time()
    for step in range(steps):
        R = random_rotation(B, dtype=torch.float32)
        x = (P @ R.transpose(-1, -2)).reshape(B, -1)              # rows are rotated points R p
        loss = ((to_mat(net(x)) - R) ** 2).sum((-1, -2)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0:
            curve.append([step, loss.item()])
    with torch.no_grad():
        R = random_rotation(20000, generator=torch.Generator().manual_seed(7), dtype=torch.float32)
        x = (P @ R.transpose(-1, -2)).reshape(len(R), -1)
        ang = torch.rad2deg(geodesic_angle(to_mat(net(x)).double(), R.double()))
    res = dict(mean=ang.mean().item(), median=ang.median().item(), p99=ang.quantile(0.99).item(),
               max=ang.max().item(), seconds=round(time.time() - t0), curve=curve,
               worst_true_angle=math.degrees(geodesic_angle(torch.eye(3), R[ang.argmax()]).item()))
    true = torch.rad2deg(geodesic_angle(torch.eye(3, dtype=torch.float64), R.double()))
    res["by_true_angle"] = [[lo, ang[(true >= lo) & (true < lo + 30)].mean().item(),
                             ang[(true >= lo) & (true < lo + 30)].max().item()] for lo in range(0, 180, 30)]
    print(f"{rep:11s} mean {res['mean']:6.2f}  median {res['median']:6.2f}  p99 {res['p99']:7.2f}  "
          f"max {res['max']:7.2f} deg   ({res['seconds']} s)")
    return res


if __name__ == "__main__":
    torch.set_num_threads(4)
    reps = [sys.argv[1]] if len(sys.argv) > 1 else list(REPS)
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
    path = "../../assets/3d-basics/rot_regress.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    allres = json.load(open(path)) if os.path.exists(path) else {}
    for rep in reps:
        allres[rep] = run(rep, steps)
        json.dump(allres, open(path, "w"), indent=1)
