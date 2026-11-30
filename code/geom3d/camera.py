"""Pinhole camera: intrinsics, world <-> camera <-> pixel, and per-pixel rays (as used by NeRF / 3DGS).

Conventions (blog post /3d-basics/ section 4):
  * camera frame = OpenCV: x right, y down, z forward (looking along +z)
  * extrinsics as camera-to-world  c2w = [[R, t], [0, 1]]: columns of R are the camera axes in world
    coordinates, t is the camera center; world-to-camera is its inverse  w2c = [[R^T, -R^T t], [0, 1]]
  * pixel (u, v): u to the right, v down, pixel centers at integer + 0.5
NeRF's Blender data and OpenGL use x right, y UP, z BACKWARD; opengl_to_opencv() converts a c2w.
"""
import math

import torch
import torch.nn.functional as F

from rotations import apply_transform, invert_transform, make_transform


def intrinsics(W, H, fov_x_deg):
    """K for a W x H image with horizontal field of view fov_x; square pixels, principal point at center."""
    f = 0.5 * W / math.tan(math.radians(fov_x_deg) / 2)
    return torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=torch.float64)


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """OpenCV c2w of a camera at `eye` looking at `target`; `up` is the world up direction."""
    eye, target, up = (torch.as_tensor(v, dtype=torch.float64) for v in (eye, target, up))
    z = F.normalize(target - eye, dim=-1)                 # forward
    x = F.normalize(torch.cross(z, up, dim=-1), dim=-1)   # right  (forward x up, since y points down)
    y = torch.cross(z, x, dim=-1)                         # down
    return make_transform(torch.stack([x, y, z], -1), eye)


def opengl_to_opencv(c2w_gl):
    """Flip the camera's y and z axes: OpenGL (y up, z back) -> OpenCV (y down, z forward)."""
    flip = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=c2w_gl.dtype))
    return c2w_gl @ flip


def project(K, c2w, X):
    """World points X (N, 3) -> pixels (N, 2) and depth z (N,)."""
    Xc = apply_transform(invert_transform(c2w), X)        # camera coordinates
    z = Xc[:, 2]
    uv = (Xc @ K.T)[:, :2] / z[:, None]                   # (f x / z + cx, f y / z + cy)
    return uv, z


def pixel_rays(K, c2w, W, H):
    """One ray per pixel center: origins (H, W, 3) and unit directions (H, W, 3) in world coordinates."""
    rows = torch.arange(H, dtype=K.dtype) + 0.5               # pixel centers
    cols = torch.arange(W, dtype=K.dtype) + 0.5
    v, u = torch.meshgrid(rows, cols, indexing="ij")
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    d_cam = torch.stack([x, y, torch.ones_like(u)], -1)
    d_world = F.normalize(d_cam @ c2w[:3, :3].T, dim=-1)  # rotate only: directions ignore translation
    o_world = c2w[:3, 3].expand_as(d_world)
    return o_world, d_world
