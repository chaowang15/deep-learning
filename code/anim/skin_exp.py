"""Experiment of section 6: LBS vs DQS on a two-bone cylinder (bend and twist). A few seconds.

    python skin_exp.py      # -> assets/3d-animation/skin_*.png, skin.json
"""
from figstyle import C, dump, plt, save   # first: it limits BLAS threads before numpy loads
import numpy as np
from rig import Skeleton, inv_T, rot_x, rot_z
from skinning import cylinder, dqs, lbs, mesh_volume, smoothstep_weights

L, R0, WIDTH = 4.0, 0.5, 1.0                     # length, radius, width of the blend region
V, F, (NL, NA) = cylinder(L, R0)
W = smoothstep_weights(V[:, 0], [L / 2], WIDTH)  # (N, 2): bone 0 = [0, 2], bone 1 = [2, 4]
skel = Skeleton(["upper", "lower"], [-1, 0], [[0, 0, 0], [L / 2, 0, 0]])
B_inv = inv_T(skel.bind())
VOL0 = mesh_volume(V, F)
MID = (NL - 1) // 2                              # the ring at the joint, x = 2, w = 0.5 / 0.5


def pose(rot1):
    rot = np.stack([np.eye(3), rot1])
    return skel.fk(rot) @ B_inv                  # skinning matrices M_j = G_j B_j^-1


def seg_dist(P, a, b):
    t = np.clip((P - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * (b - a)), axis=1)


def bend_metrics(P, M):
    """Distance of every surface vertex to the posed skeleton (union of the two bones)."""
    j, e = M[1, :3, 3] + M[1, :3, :3] @ [L / 2, 0, 0], M[1, :3, :3] @ [L, 0, 0] + M[1, :3, 3]
    side = P[:NL * NA]
    d = np.minimum(seg_dist(side, np.zeros(3), j), seg_dist(side, j, e))
    ring = P[MID * NA:(MID + 1) * NA]
    # thickness of the joint ring in the bending plane: |top - bottom| / 2r (top = angle 0)
    thick = np.linalg.norm(ring[0] - ring[NA // 2]) / (2 * R0)
    return dict(min_d=d.min() / R0, max_d=d.max() / R0, thick=thick)


def twist_profile(P):
    """Mean distance of each ring to the x axis (the axis of both bones under a twist)."""
    rings = P[:NL * NA].reshape(NL, NA, 3)
    return np.linalg.norm(rings[..., 1:], axis=-1).mean(1) / R0


res = {"setup": dict(length=L, radius=R0, width=WIDTH, n_vertices=len(V), volume0=VOL0)}
angles = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180]
for kind in ["bend", "twist"]:
    rows = []
    for deg in angles:
        rot1 = rot_z(np.radians(deg)) if kind == "bend" else rot_x(np.radians(deg))
        M = pose(rot1)
        row = {"deg": deg}
        for name, fn in [("lbs", lbs), ("dqs", dqs)]:
            P = fn(V, W, M)
            row[name] = {"volume": mesh_volume(P, F) / VOL0}
            if kind == "bend":
                row[name].update(bend_metrics(P, M))
            else:
                prof = twist_profile(P)
                row[name].update(min_radius=prof.min(), max_radius=prof.max())
        rows.append(row)
    res[kind] = rows

for kind in ["bend", "twist"]:
    print(kind)
    for r in res[kind]:
        a, b = r["lbs"], r["dqs"]
        if kind == "bend":
            print(f"  {r['deg']:3d}  LBS vol {a['volume']:.3f} thick {a['thick']:.3f} "
                  f"min {a['min_d']:.3f} max {a['max_d']:.3f} | DQS vol {b['volume']:.3f} "
                  f"thick {b['thick']:.3f} min {b['min_d']:.3f} max {b['max_d']:.3f}")
        else:
            print(f"  {r['deg']:3d}  LBS vol {a['volume']:.3f} min_r {a['min_radius']:.3f} | "
                  f"DQS vol {b['volume']:.3f} min_r {b['min_radius']:.3f}")
dump(res, "skin.json")

# ------------------------------------------------------------------ figures
weight_color = plt.get_cmap("coolwarm")


def draw_side(ax, P, M, title):
    """Side view (x-y) of the deformed cylinder: rings colored by w_1, plus the skeleton."""
    rings = P[:NL * NA].reshape(NL, NA, 3)
    w1 = W[:NL * NA, 1].reshape(NL, NA)[:, 0]
    for i in range(0, NL, 2):
        r = np.vstack([rings[i], rings[i][:1]])
        ax.plot(r[:, 0], r[:, 1], color=weight_color(w1[i]), lw=0.7)
    for k in [0, NA // 2]:
        ax.plot(rings[:, k, 0], rings[:, k, 1], color="#202124", lw=1.0)
    j = M[1, :3, :3] @ [L / 2, 0, 0] + M[1, :3, 3]
    e = M[1, :3, :3] @ [L, 0, 0] + M[1, :3, 3]
    ax.plot([0, j[0], e[0]], [0, j[1], e[1]], "-o", color="#344054", lw=1.6, ms=3.5)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(-0.1, 3.6)
    ax.set_ylim(-0.75, 2.4)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


fig, axs = plt.subplots(2, 3, figsize=(10, 5.6))
for c, deg in enumerate([60, 90, 135]):
    M = pose(rot_z(np.radians(deg)))
    for r, (name, fn, lab) in enumerate([("lbs", lbs, "LBS"), ("dqs", dqs, "DQS")]):
        row = next(x for x in res["bend"] if x["deg"] == deg)[name]
        draw_side(axs[r, c], fn(V, W, M), M,
                  f"{lab}，弯曲 {deg}°\n体积 {row['volume']:.2f}，关节处厚度 {row['thick']:.2f}")
fig.tight_layout()
save(fig, "skin_bend.png")

fig = plt.figure(figsize=(10, 5.4))
for c, deg in enumerate([90, 135, 180]):
    M = pose(rot_x(np.radians(deg)))
    for r, (name, fn, lab) in enumerate([("lbs", lbs, "LBS"), ("dqs", dqs, "DQS")]):
        ax = fig.add_subplot(2, 3, r * 3 + c + 1, projection="3d")
        P = fn(V, W, M)[:NL * NA].reshape(NL, NA, 3)
        P = np.concatenate([P, P[:, :1]], 1)
        w1 = W[:NL * NA, 1].reshape(NL, NA)
        col = weight_color(np.concatenate([w1, w1[:, :1]], 1))
        stripe = (np.arange(NA + 1) * 12 // NA) % 2 == 1   # 12 stripes around: shows the twist
        col[:, stripe, :3] *= 0.55
        ax.plot_surface(P[..., 0], P[..., 1], P[..., 2], facecolors=col, rstride=1, cstride=1,
                        linewidth=0, shade=False)
        row = next(x for x in res["twist"] if x["deg"] == deg)[name]
        ax.set_title(f"{lab}，扭转 {deg}°\n最细处半径 {row['min_radius']:.2f}，"
                     f"体积 {row['volume']:.2f}", fontsize=9.5)
        ax.set_box_aspect((4, 1.1, 1.1))
        ax.set_xlim(0, 4); ax.set_ylim(-0.55, 0.55); ax.set_zlim(-0.55, 0.55)
        ax.view_init(elev=22, azim=-62)
        ax.set_axis_off()
fig.subplots_adjust(left=0, right=1, top=0.93, bottom=0.0, wspace=0.0, hspace=0.12)
save(fig, "skin_twist.png")

fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
deg = np.array(angles)
half = np.cos(np.radians(deg) / 2)
for name, lab in [("lbs", "LBS"), ("dqs", "DQS")]:
    axs[0].plot(deg, [r[name]["thick"] for r in res["bend"]], "-o", ms=3, color=C[name],
                label=lab)
    axs[1].plot(deg, [r[name]["volume"] for r in res["bend"]], "-o", ms=3, color=C[name],
                label=f"{lab}，弯曲")
    axs[1].plot(deg, [r[name]["volume"] for r in res["twist"]], "--s", ms=3, color=C[name],
                label=f"{lab}，扭转")
    axs[2].plot(deg, [r[name]["min_radius"] for r in res["twist"]], "-o", ms=3, color=C[name],
                label=lab)
for a in (axs[0], axs[2]):
    a.plot(deg, half, ":", color=C["ref"], label="cos(φ/2)")
axs[0].set_title("弯曲：关节处截面的厚度 / 2r")
axs[1].set_title("体积 / 绑定姿态的体积")
axs[2].set_title("扭转：最细处的半径 / r")
for a in axs:
    a.set_xlabel("关节转角 φ（度）")
    a.set_xticks([0, 45, 90, 135, 180])
    a.legend(frameon=False, fontsize=8)
fig.tight_layout()
save(fig, "skin_metrics.png")

# weights along the cylinder
fig, ax = plt.subplots(1, 1, figsize=(6.2, 2.4))
xs = np.linspace(0, L, 400)
Wx = smoothstep_weights(xs, [L / 2], WIDTH)
ax.plot(xs, Wx[:, 0], color=C["gt"], label="w₀（上臂）")
ax.plot(xs, Wx[:, 1], color=C["lbs"], label="w₁（前臂）")
ax.axvspan(L / 2 - WIDTH / 2, L / 2 + WIDTH / 2, color="#f2f4f7")
ax.axvline(L / 2, color=C["ref"], ls=":", lw=1)
ax.text(L / 2 + 0.04, 0.52, "关节", color=C["ref"], fontsize=9)
ax.set_xlabel("沿圆柱的位置 x")
ax.set_ylabel("权重")
ax.legend(frameon=False, fontsize=8, loc="center left")
fig.tight_layout()
save(fig, "skin_weights.png")
