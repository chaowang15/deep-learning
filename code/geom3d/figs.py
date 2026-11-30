"""Figures for /3d-basics/:  python figs.py   (needs ../../assets/3d-basics/rot_regress.json from rot_regress.py)"""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from rotations import axis_angle_to_matrix, matrix_to_euler, matrix_to_quat, matrix_to_rot6d

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "font.sans-serif": ["WenQuanYi Zen Hei", "PingFang SC", "DejaVu Sans"]})
OUT = "../../assets/3d-basics/"
C = {"euler": "#d1495b", "axis_angle": "#edae49", "quaternion": "#8e7dbe", "rot6d": "#00798c", "svd9d": "#30638e"}
LABEL = {"euler": "欧拉角 (3)", "axis_angle": "轴角 (3)", "quaternion": "四元数 (4)", "rot6d": "6D", "svd9d": "9D + SVD"}

# 1. a continuous rotation, and what each representation does with it
th = torch.linspace(0, 2 * math.pi, 721, dtype=torch.float64)
axis = torch.nn.functional.normalize(torch.tensor([0.3, 0.2, 1.0], dtype=torch.float64), dim=0)
R = axis_angle_to_matrix(th[:, None] * axis)
deg = th.rad2deg()
fig, ax = plt.subplots(1, 3, figsize=(11, 3.0))
e = matrix_to_euler(R).rad2deg()
for i, n in enumerate(["yaw", "pitch", "roll"]):
    ax[0].plot(deg, e[:, i], lw=1.4, label=n)
ax[0].set_title("欧拉角 (度)")
q = matrix_to_quat(R)
for i, n in enumerate("wxyz"):
    ax[1].plot(deg, q[:, i], lw=1.4, label=n)
ax[1].set_title("四元数 (取 w ≥ 0)")
r6 = matrix_to_rot6d(R)
for i in range(6):
    ax[2].plot(deg, r6[:, i], lw=1.2)
ax[2].set_title("6D (R 的前两列)")
for a in ax:
    a.axvline(180, color="#999", ls=":", lw=1)
    a.set_xlabel("绕固定轴转过的角度 (度)")
    a.set_xticks([0, 90, 180, 270, 360])
ax[0].legend(fontsize=8, frameon=False); ax[1].legend(fontsize=8, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(OUT + "continuity.png", dpi=160); plt.close(fig)

# 2. regression experiment
res = json.load(open(OUT + "rot_regress.json"))
names = [n for n in ["euler", "axis_angle", "quaternion", "rot6d", "svd9d"] if n in res]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.25, 1]})
xs = range(len(names)); w = 0.26
for k, (key, lab) in enumerate([("median", "中位数"), ("p99", "99% 分位"), ("max", "最大")]):
    vals = [res[n][key] for n in names]
    bars = ax[0].bar([x + (k - 1) * w for x in xs], vals, w, label=lab,
                     color=["#9bb7d4", "#4f81bd", "#1f3d6b"][k])
    for b, v in zip(bars, vals):
        ax[0].text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.1f}" if v < 100 else f"{v:.0f}",
                   ha="center", fontsize=7)
ax[0].set_yscale("log"); ax[0].set_ylim(0.1, 600)
ax[0].set_xticks(list(xs)); ax[0].set_xticklabels([LABEL[n] for n in names])
ax[0].set_ylabel("测试误差 (度，对数坐标)"); ax[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
for n in names:
    c = res[n]["curve"]
    ax[1].plot([s for s, _ in c], [v for _, v in c], color=C[n], lw=1.3, label=LABEL[n])
ax[1].set_yscale("log"); ax[1].set_xlabel("训练步数"); ax[1].set_ylabel("训练损失 ‖R̂ − R‖²")
ax[1].legend(frameon=False, fontsize=8, ncol=3, loc="center", bbox_to_anchor=(0.6, 0.355), handlelength=1.2, columnspacing=1.0)
fig.tight_layout(); fig.savefig(OUT + "rot_regress.png", dpi=160); plt.close(fig)
print("saved", OUT)
