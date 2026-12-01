"""Section 10: retarget a procedural walk between two skeletons. About a second.

Source: T-pose bind, every joint frame aligned with the world axes (rest rotations = identity).
Target: longer legs, shorter arms, A-pose bind (arms 45 deg down), and joint frames whose
local +y axis points along the bone (a common DCC convention), so local axes differ.

    python retarget.py      # -> assets/3d-animation/retarget_*.png, retarget.json
"""
from figstyle import C, dump, plt, save   # first: it limits BLAS threads before numpy loads
import numpy as np
from ik import two_bone_ik
from rig import Skeleton, rot_x, rot_y, rot_z, rotation_angle

NAMES = ["pelvis", "spine", "chest", "head",
         "l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist",
         "l_hip", "l_knee", "l_ankle", "l_toe", "r_hip", "r_knee", "r_ankle", "r_toe"]
PARENTS = [-1, 0, 1, 2, 2, 4, 5, 2, 7, 8, 0, 10, 11, 12, 0, 14, 15, 16]
CHILD = {0: 1, 1: 2, 2: 3, 4: 5, 5: 6, 7: 8, 8: 9, 10: 11, 11: 12, 12: 13, 14: 15, 15: 16,
         16: 17}
# x forward, y up, z to the character's left
SRC_OFF = [[0, 1.0, 0], [0, .25, 0], [0, .25, 0], [0, .25, 0],
           [0, .15, .2], [0, 0, .3], [0, 0, .28], [0, .15, -.2], [0, 0, -.3], [0, 0, -.28],
           [0, -.05, .1], [0, -.45, 0], [0, -.45, 0], [.15, -.05, 0],
           [0, -.05, -.1], [0, -.45, 0], [0, -.45, 0], [.15, -.05, 0]]
src = Skeleton(NAMES, PARENTS, SRC_OFF)
J = len(NAMES)


def frame_along(d, ref=np.array([1.0, 0, 0])):
    """A rotation whose +y column points along d (the bone), +x as close to ref as possible."""
    y = d / np.linalg.norm(d)
    x = ref - (ref @ y) * y
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0, 0, 1.0]) - y[2] * y
    x = x / np.linalg.norm(x)
    return np.stack([x, y, np.cross(x, y)], 1)


def skeleton_from_globals(pos, Grot):
    """Bind-pose joint positions and frame orientations in model space -> local offsets and
    rest rotations: offset_j = Gr_p^T (pos_j - pos_p), rest_rot_j = Gr_p^T Gr_j."""
    off, rest = np.zeros((J, 3)), np.zeros((J, 3, 3))
    for j, p in enumerate(PARENTS):
        Pr, Pp = (np.eye(3), np.zeros(3)) if p < 0 else (Grot[p], pos[p])
        off[j], rest[j] = Pr.T @ (pos[j] - Pp), Pr.T @ Grot[j]
    return Skeleton(NAMES, PARENTS, off, rest)


# target bind pose: scale the bones, lower the arms to an A-pose, y-along-bone frames
scale = {"spine": 1.1, "chest": 1.1, "head": 1.0, "l_hip": 1.0, "r_hip": 1.0,
         "l_knee": 1.25, "r_knee": 1.25, "l_ankle": 1.1, "r_ankle": 1.1}
tpos = np.zeros((J, 3))
for j, p in enumerate(PARENTS):
    o = np.array(SRC_OFF[j]) * (0.9 if "elbow" in NAMES[j] or "wrist" in NAMES[j] else
                                scale.get(NAMES[j], 1.0))
    if NAMES[j] in ("l_elbow", "l_wrist"):
        o = rot_x(np.radians(45)) @ o                    # left arm (+z) rotated down
    if NAMES[j] in ("r_elbow", "r_wrist"):
        o = rot_x(np.radians(-45)) @ o
    tpos[j] = o if p < 0 else tpos[p] + o
tpos[:, 1] += 0.05 - tpos[NAMES.index("l_ankle"), 1]   # ankle 0.05 above the ground
Grot_t = np.stack([frame_along(tpos[CHILD[j]] - tpos[j]) if j in CHILD else
                   frame_along(tpos[j] - tpos[PARENTS[j]]) for j in range(J)])
tgt = skeleton_from_globals(tpos, Grot_t)
H_SRC = src.bind()[0, 1, 3]                              # pelvis height
H_TGT = tgt.bind()[0, 1, 3]


# ------------------------------------------------------------------ source motion: a walk
def source_walk(n=60, fps=30.0):
    w = 2 * np.pi / 1.0                                  # one gait cycle per second
    rot = np.tile(np.eye(3), (n, J, 1, 1))
    for f in range(n):
        t = f / fps
        for side, ph, s in [("l", 0.0, 1), ("r", np.pi, -1)]:
            i = NAMES.index
            rot[f, i(f"{side}_hip")] = rot_z(np.radians(25) * np.sin(w * t + ph))
            bend = 0.5 * (1 + np.cos(w * t + ph - 0.3))  # swing: hip angle rising
            rot[f, i(f"{side}_knee")] = rot_z(-np.radians(8 + 45 * bend ** 2))
            rot[f, i(f"{side}_ankle")] = rot_z(np.radians(10 * np.sin(w * t + ph + 0.8)))
            swing = -np.radians(20) * np.sin(w * t + ph)            # arm opposite to leg
            rot[f, i(f"{side}_shoulder")] = rot_z(swing) @ rot_x(s * np.radians(80))
            rot[f, i(f"{side}_elbow")] = rot_y(s * np.radians(20))
    # root: keep the lower ankle on the ground and planted (no sliding in the source)
    root = np.zeros((n, 3))
    contact = np.zeros((n, 2), bool)                     # stance foot = the lower ankle
    for f in range(n):
        G = src.fk(rot[f], root[f])
        ank = G[[12, 16], :3, 3]
        k = ank[:, 1].argmin()
        contact[f, k] = True
        root[f, 1] += 0.05 - ank[k, 1]
        if f + 1 < n:
            G1 = src.fk(rot[f + 1], root[f])
            root[f + 1] = root[f]
            root[f + 1, 0] -= G1[[12, 16][k], 0, 3] - ank[k, 0]   # stance foot stays put
    return rot, root, contact


# ------------------------------------------------------------------ retargeting
def global_rotations(skel, rot):
    return skel.fk(rot)[..., :3, :3]


def align(a, b):
    """Smallest rotation taking direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), a @ b
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def reference_pose(skel, ref_skel):
    """Pose `skel` so that every bone points the same way as in `ref_skel`'s bind pose (the
    common reference pose, here the T-pose). Returns its global rotations."""
    Pref = ref_skel.bind()[:, :3, 3]
    Gr = skel.bind()[:, :3, :3].copy()
    P = skel.bind()[:, :3, 3].copy()
    for j in range(J):                                   # parents first
        p = PARENTS[j]
        if p >= 0:
            Gr[j] = Gr[p] @ skel.rest_rot[j]
            P[j] = P[p] + Gr[p] @ skel.offsets[j]
        if j in CHILD:
            c = CHILD[j]
            Gr[j] = align(Gr[j] @ skel.offsets[c], Pref[c] - Pref[j]) @ Gr[j]
    return Gr


def to_local(skel, Gr):
    """Global rotations -> the `rot` argument of Skeleton.fk (on top of the rest rotations)."""
    rot = np.empty_like(Gr)
    for j, p in enumerate(PARENTS):
        Lr = Gr[j] if p < 0 else Gr[p].T @ Gr[j]
        rot[j] = skel.rest_rot[j].T @ Lr
    return rot


def retarget(rot_s, root_s, scale_root=True):
    """Eq. (16): R_t(t) = R_s(t) R_s(ref)^T R_t(ref) in model space, then back to local."""
    Gs_ref = src.bind()[:, :3, :3]                       # source bind = reference (T-pose)
    Gt_ref = reference_pose(tgt, src)
    out = np.empty_like(rot_s)
    for f in range(len(rot_s)):
        Gs = global_rotations(src, rot_s[f])
        Gt = Gs @ np.swapaxes(Gs_ref, -1, -2) @ Gt_ref
        out[f] = to_local(tgt, Gt)
    root = root_s * (H_TGT / H_SRC if scale_root else 1.0)
    return out, root


def foot_ik(rot, root, contact):
    """Pin each foot during contact to where it was at the start of the contact (two-bone IK)."""
    rot = rot.copy()
    for side, (hip, knee, ank) in enumerate([(10, 11, 12), (14, 15, 16)]):
        pin = None
        for f in range(len(rot)):
            if not contact[f, side]:
                pin = None
                continue
            G = tgt.fk(rot[f], root[f])
            if pin is None:
                pin = G[ank, :3, 3].copy()
                pin[1] = tgt.bind()[ank, 1, 3]           # on the ground
            P = G[:, :3, 3]
            la, lb = np.linalg.norm(P[knee] - P[hip]), np.linalg.norm(P[ank] - P[knee])
            pole = P[knee] + G[0, :3, :3] @ np.array([1.0, 0, 0])   # knee points forward
            mid, end = two_bone_ik(P[hip], pin, la, lb, pole)
            Gr = G[:, :3, :3].copy()
            R_hip = align(P[knee] - P[hip], mid - P[hip])
            Gr[hip] = R_hip @ Gr[hip]
            Gr[knee] = align(R_hip @ (P[ank] - P[knee]), end - mid) @ R_hip @ Gr[knee]
            # keep the ankle's world orientation (only hip and knee move)
            r = to_local(tgt, Gr)
            rot[f, hip], rot[f, knee] = r[hip], r[knee]
            rot[f, ank] = tgt.rest_rot[ank].T @ Gr[knee].T @ G[ank, :3, :3]
    return rot


# ------------------------------------------------------------------ metrics
def metrics(skel, rot, root, contact, ground):
    G = np.stack([skel.fk(r, t) for r, t in zip(rot, root)])
    P = G[..., :3, 3]
    Gs = np.stack([src.fk(r, t) for r, t in zip(rot_s, root_s)])
    Ps = Gs[..., :3, 3]
    out = {}
    for name, (a, b) in {"upper_arm": (4, 5), "forearm": (5, 6), "thigh": (10, 11),
                         "shin": (11, 12)}.items():
        dt, ds = P[:, b] - P[:, a], Ps[:, b] - Ps[:, a]
        cos = (dt * ds).sum(-1) / np.linalg.norm(dt, axis=-1) / np.linalg.norm(ds, axis=-1)
        out[f"{name}_deg"] = float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())
    slide, height = [], []
    for side, ank in enumerate([12, 16]):
        for f in range(1, len(rot)):
            if contact[f, side] and contact[f - 1, side]:
                slide.append(np.linalg.norm(P[f, ank, [0, 2]] - P[f - 1, ank, [0, 2]]))
                height.append(abs(P[f, ank, 1] - ground))
    out["slide_per_frame"] = float(np.mean(slide))
    out["contact_height_err"] = float(np.mean(height))
    return out, P


rot_s, root_s, contact = source_walk()
ground_s, ground_t = 0.05, tgt.bind()[12, 1, 3]
cases = {
    "source": (src, rot_s, root_s),
    "copy": (tgt, rot_s, root_s),                                  # copy the channel values
    "retarget_noscale": (tgt, *retarget(rot_s, root_s, scale_root=False)),
    "retarget": (tgt, *retarget(rot_s, root_s)),
}
r_rot, r_root = retarget(rot_s, root_s)
cases["retarget_ik"] = (tgt, foot_ik(r_rot, r_root, contact), r_root)
res = {"hip_height": {"source": H_SRC, "target": H_TGT},
       "contact_frames": int(contact.sum())}
poses = {}
for k, (sk, r, t) in cases.items():
    res[k], poses[k] = metrics(sk, r, t, contact, ground_s if k == "source" else ground_t)
    print(f"{k:17s}", {a: round(b, 4) for a, b in res[k].items()})
dump(res, "retarget.json")

# ------------------------------------------------------------------ figures
BONES = [(j, p) for j, p in enumerate(PARENTS) if p >= 0]


def draw(ax, P, col, view="side", lw=1.8):
    a, b = (0, 1) if view == "side" else (2, 1)
    for j, p in BONES:
        left = NAMES[j].startswith("l_")
        ax.plot([P[p, a], P[j, a]], [P[p, b], P[j, b]], color=col, lw=lw,
                alpha=1.0 if left or view == "front" else 0.45)
    ax.plot(P[:, a], P[:, b], "o", color=col, ms=2)


LAB = {"source": "源动作（T-pose 骨架）", "copy": "直接拷贝局部旋转",
       "retarget": "相对参考姿态转换 + 根运动缩放", "retarget_ik": "再加脚部 IK"}
COL = {"source": C["ref"], "copy": C["lbs"], "retarget": C["gt"], "retarget_ik": C["dqs"]}
fig, axs = plt.subplots(1, 5, figsize=(13, 2.9),
                        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 0.55]})
binds = [(src.bind()[:, :3, 3], "源骨架的绑定姿态：T-pose"),
         (tgt.bind()[:, :3, 3], "目标骨架的绑定姿态：A-pose")]
for ax, k in zip(axs[:4], ["source", "copy", "retarget", "retarget_ik"]):
    for f in [0, 12, 24]:
        draw(ax, poses[k][f], COL[k])
    ax.axhline(0, color="#98a2b3", lw=0.8)
    ax.set_title(LAB[k], fontsize=9.5)
    ax.set_aspect("equal")
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(-0.25, 2.1)
    ax.set_xticks([]); ax.set_yticks([])
draw(axs[4], binds[0][0], C["ref"], "front", 1.2)
draw(axs[4], binds[1][0] + [0, 0, 0], C["lbs"], "front", 1.2)
axs[4].set_title("正面：两个绑定姿态\n灰 = 源，红 = 目标", fontsize=9.5)
axs[4].set_aspect("equal"); axs[4].set_xticks([]); axs[4].set_yticks([])
axs[4].set_xlim(-0.85, 0.85); axs[4].set_ylim(-0.25, 2.1)
fig.tight_layout()
save(fig, "retarget_poses.png")

fig, ax = plt.subplots(1, 1, figsize=(7.2, 2.8))
tt = np.arange(len(rot_s))
for k in ["source", "retarget_noscale", "retarget", "retarget_ik"]:
    ax.plot(tt, poses[k][:, 12, 0], color=COL.get(k, C["aux"]),
            label={"retarget_noscale": "转换旋转，根运动不缩放"}.get(k, LAB.get(k)),
            ls="--" if k == "retarget_noscale" else "-")
for f in tt[contact[:, 0]]:
    ax.axvspan(f - 0.5, f + 0.5, color="#f2f4f7", lw=0)
ax.set_xlabel("帧（灰色背景 = 左脚着地）")
ax.set_ylabel("左脚踝的前后位置 x")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
save(fig, "retarget_foot.png")
