"""A minimal BVH reader and forward kinematics (NumPy), section 11.1.

    python bvh.py      # parses SAMPLE below and prints joint positions of every frame

BVH: HIERARCHY gives each joint's OFFSET (bone vector in the parent's frame) and CHANNELS;
MOTION gives one line of numbers per frame, in the order the channels were declared.
Rotations are in degrees; the local rotation is the product of the axis rotations in the
order the channels are listed (Zrotation Xrotation Yrotation -> R = Rz @ Rx @ Ry).
"""
import numpy as np

from rig import axis_angle

SAMPLE = """HIERARCHY
ROOT Hips
{
  OFFSET 0.0 0.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Thigh
  {
    OFFSET 0.0 -1.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Shin
    {
      OFFSET 0.0 -4.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET 0.0 -4.0 0.0
      }
    }
  }
}
MOTION
Frames: 3
Frame Time: 0.033333
0.0 9.0 0.0   0.0 0.0 0.0   0.0 0.0 0.0    0.0 0.0 0.0
0.0 9.0 0.0   0.0 0.0 0.0  30.0 0.0 0.0  -60.0 0.0 0.0
1.0 9.0 0.0  90.0 0.0 0.0   0.0 0.0 0.0    0.0 0.0 0.0
"""
AXIS = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}


def parse_bvh(text):
    tok = text.split()
    names, parents, offsets, channels = [], [], [], []
    stack, i = [], 0
    while tok[i] != "MOTION":
        w = tok[i]
        if w in ("ROOT", "JOINT", "End"):
            name = tok[i + 1] if w != "End" else names[stack[-1]] + "_end"
            names.append(name)
            parents.append(stack[-1] if stack else -1)
            channels.append([])
            offsets.append(None)
            i += 2
        elif w == "{":
            stack.append(len(names) - 1)
            i += 1
        elif w == "}":
            stack.pop()
            i += 1
        elif w == "OFFSET":
            offsets[stack[-1]] = [float(x) for x in tok[i + 1:i + 4]]
            i += 4
        elif w == "CHANNELS":
            n = int(tok[i + 1])
            channels[stack[-1]] = tok[i + 2:i + 2 + n]
            i += 2 + n
        else:
            i += 1
    n_frames = int(tok[i + 2])
    frame_time = float(tok[i + 5])
    data = np.array(tok[i + 6:], float).reshape(n_frames, -1)
    return dict(names=names, parents=parents, offsets=np.array(offsets), channels=channels,
                frame_time=frame_time, motion=data)


def bvh_fk(b):
    """Global joint positions (F, J, 3)."""
    F, J = len(b["motion"]), len(b["names"])
    pos = np.zeros((F, J, 3))
    for f in range(F):
        row, col = b["motion"][f], 0
        G = [None] * J
        for j in range(J):
            R, t = np.eye(3), b["offsets"][j].copy()
            for ch in b["channels"][j]:                  # in the declared order
                v = row[col]
                col += 1
                if ch.endswith("position"):
                    t[AXIS[ch[0]].index(1)] += v         # root: offset + position channel
                else:
                    R = R @ axis_angle(AXIS[ch[0]], np.radians(v))
            p = b["parents"][j]
            if p < 0:
                G[j] = (R, t)
            else:
                Rp, tp = G[p]
                G[j] = (Rp @ R, tp + Rp @ t)             # G_j = G_p @ L_j
            pos[f, j] = G[j][1]
    return pos


if __name__ == "__main__":
    b = parse_bvh(SAMPLE)
    print(b["names"], b["parents"], b["motion"].shape)
    np.set_printoptions(precision=3, suppress=True)
    for f, P in enumerate(bvh_fk(b)):
        print(f"frame {f}:", P.round(3).tolist())
