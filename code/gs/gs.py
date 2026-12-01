"""3D Gaussian Splatting (Kerbl et al. 2023) in plain PyTorch, without tiles.

Every function follows the blog post /3dgs/ and the camera conventions of /3d-basics/:
OpenCV camera (x right, y down, z forward), w2c = world-to-camera 4x4, pixel centers at i + 0.5,
quaternions (w, x, y, z). The rasterizer evaluates every Gaussian at every pixel, so it is only
meant for a few thousand Gaussians at small resolutions; the CUDA rasterizers (the official
diff-gaussian-rasterization, gsplat) do the same math per 16 x 16 tile.

    covariance()   Sigma = R S S^T R^T from log-scales and (unnormalized) quaternions
    sh_to_rgb()    view-dependent colour from spherical-harmonics coefficients, degree 0-3
    project()      world -> camera -> pixel; 2D covariance J W Sigma W^T J^T + 0.3 I
    rasterize()    sort by depth, evaluate the 2D Gaussians, front-to-back alpha blending
    render()       all of the above for one camera
"""
import math
import os
import sys

import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "geom3d"))
from rotations import quat_to_matrix  # noqa: E402  (normalizes q, w first)

# real spherical harmonics constants, same values and signs as the official CUDA code
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
         -1.0925484305920792, 0.5462742152960396)
SH_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
         -0.4570457994644658, 1.445305721320277, -0.5900435899266435)


def covariance(log_scales, quats):
    """(N, 3), (N, 4) -> (N, 3, 3). M = R S, Sigma = M M^T: symmetric and PSD by construction."""
    R = quat_to_matrix(quats)
    M = R * torch.exp(log_scales)[..., None, :]          # R @ diag(s): scales the columns of R
    return M @ M.transpose(-1, -2)


def sh_basis(dirs, degree):
    """Real SH basis Y_lm(d) for unit directions (N, 3) -> (N, (degree + 1)^2)."""
    x, y, z = dirs.unbind(-1)
    out = [torch.full_like(x, SH_C0)]
    if degree > 0:
        out += [-SH_C1 * y, SH_C1 * z, -SH_C1 * x]
    if degree > 1:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        out += [SH_C2[0] * xy, SH_C2[1] * yz, SH_C2[2] * (2 * zz - xx - yy),
                SH_C2[3] * xz, SH_C2[4] * (xx - yy)]
    if degree > 2:
        out += [SH_C3[0] * y * (3 * xx - yy), SH_C3[1] * xy * z,
                SH_C3[2] * y * (4 * zz - xx - yy), SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
                SH_C3[4] * x * (4 * zz - xx - yy), SH_C3[5] * z * (xx - yy),
                SH_C3[6] * x * (xx - 3 * yy)]
    return torch.stack(out, -1)


def sh_to_rgb(sh, dirs, degree):
    """sh (N, K, 3) with K >= (degree + 1)^2, dirs (N, 3) unit -> rgb (N, 3), >= 0."""
    basis = sh_basis(dirs, degree)                                  # (N, (degree + 1)^2)
    rgb = (basis[..., None] * sh[:, :basis.shape[-1]]).sum(1) + 0.5
    return rgb.clamp(min=0.0)


def rgb_to_sh(rgb):
    """Degree-0 coefficient that gives colour rgb:  rgb = SH_C0 * c0 + 0.5."""
    return (rgb - 0.5) / SH_C0


def project(means, covs, K, w2c, W, H, near=0.2, eps2d=0.3):
    """World-space Gaussians -> pixel-space 2D Gaussians.
    Returns uv (N, 2) pixel coordinates of the means, cov2d (N, 2, 2), depth z (N,),
    and a mask of Gaussians in front of the near plane."""
    Rw, tw = w2c[:3, :3], w2c[:3, 3]
    p = means @ Rw.T + tw                                           # camera coordinates
    x, y, z = p.unbind(-1)
    zc = z.clamp(min=near)                                          # culled below anyway
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    uv = torch.stack([fx * x / zc + cx, fy * y / zc + cy], -1)
    # Jacobian of (x, y, z) -> (u, v) at the mean; like the official code, evaluated with x/z
    # and y/z clamped to 1.3 x the half field of view, so Gaussians far outside stay stable
    limx, limy = 1.3 * 0.5 * W / fx, 1.3 * 0.5 * H / fy
    tx, ty = (x / zc).clamp(-limx, limx) * zc, (y / zc).clamp(-limy, limy) * zc
    o = torch.zeros_like(zc)
    J = torch.stack([fx / zc, o, -fx * tx / zc ** 2,
                     o, fy / zc, -fy * ty / zc ** 2], -1).reshape(-1, 2, 3)
    JW = J @ Rw                                                     # (N, 2, 3)
    cov2d = JW @ covs @ JW.transpose(-1, -2)
    cov2d = cov2d + eps2d * torch.eye(2, dtype=covs.dtype, device=covs.device)   # low-pass
    return uv, cov2d, z, z > near


def radius(cov2d):
    """3 sigma of the larger eigenvalue, in whole pixels (as in the official code)."""
    a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
    mid, det = 0.5 * (a + c), a * c - b * b
    lam = mid + torch.sqrt((mid * mid - det).clamp(min=0.1))
    return torch.ceil(3 * torch.sqrt(lam))


def _blend(pix, uv, conic, opacity, feats, bg, eps_alpha, max_alpha, t_min):
    """Alpha blending of N depth-sorted 2D Gaussians at P pixels. feats (N, C), bg (C,)."""
    d = pix[:, None, :] - uv[None]                                  # (P, N, 2)
    a, b, c = conic[:, 0, 0], conic[:, 0, 1], conic[:, 1, 1]
    power = -0.5 * (a * d[..., 0] ** 2 + c * d[..., 1] ** 2) - b * d[..., 0] * d[..., 1]
    alpha = opacity * torch.exp(power)                              # (P, N): alpha = o G(p)
    if max_alpha is not None:
        alpha = alpha.clamp(max=max_alpha)                          # keeps 1 - alpha > 0
    if eps_alpha:
        alpha = torch.where(alpha < eps_alpha, torch.zeros_like(alpha), alpha)
    if t_min:   # early termination: drop the Gaussian that would push T below t_min, and all later
        with torch.no_grad():
            keep = torch.cumprod(1 - alpha, 1) >= t_min
        alpha = alpha * keep
    T_incl = torch.cumprod(1 - alpha, 1)                            # T_{i+1}
    T = torch.cat([torch.ones_like(T_incl[:, :1]), T_incl[:, :-1]], 1)   # T_i = prod_{j<i}
    w = T * alpha                                                   # (P, N) blending weights
    out = w @ feats + T_incl[:, -1:] * bg                           # (P, C)
    return out, 1 - T_incl[:, -1]


def rasterize(uv, cov2d, depth, feats, opacity, valid, W, H, bg, eps_alpha=1 / 255,
              max_alpha=0.99, t_min=1e-4, chunk=None):
    """Every pixel sees every (valid) Gaussian, sorted once by depth for the whole image.
    feats (N, C) are colours (or anything else to blend); bg (C,).
    Returns image (H, W, C) and accumulated opacity (H, W).
    chunk: pixels per block; with gradients each block is checkpointed to save memory."""
    order = torch.argsort(torch.where(valid, depth, torch.full_like(depth, math.inf)))
    order = order[valid[order]]                                     # front to back, culled
    uv, cov2d, feats, opacity = uv[order], cov2d[order], feats[order], opacity[order]
    a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
    det = a * c - b * b
    conic = torch.stack([c, -b, -b, a], -1).reshape(-1, 2, 2) / det[:, None, None]  # inverse
    v, u = torch.meshgrid(torch.arange(H, dtype=uv.dtype, device=uv.device) + 0.5,
                          torch.arange(W, dtype=uv.dtype, device=uv.device) + 0.5, indexing="ij")
    pix = torch.stack([u, v], -1).reshape(-1, 2)                    # pixel centers (u, v)
    args = (uv, conic, opacity, feats, bg, eps_alpha, max_alpha, t_min)
    if chunk is None or chunk >= len(pix):
        img, acc = _blend(pix, *args)
    else:
        grad = torch.is_grad_enabled() and any(t.requires_grad for t in args[:5])
        parts = [checkpoint(_blend, pix[i:i + chunk], *args, use_reentrant=False) if grad
                 else _blend(pix[i:i + chunk], *args) for i in range(0, len(pix), chunk)]
        img, acc = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    return img.reshape(H, W, -1), acc.reshape(H, W)


def render(g, K, c2w, W, H, sh_degree, bg, chunk=None, **kw):
    """g: dict with means (N, 3), log_scales (N, 3), quats (N, 4), opacity_logit (N,),
    sh (N, K, 3). Returns image (H, W, 3), opacity (H, W), and per-Gaussian means2d (N, 2)
    (pixels, keeps .grad for densification), radii (N,) and the visibility mask."""
    w2c = torch.linalg.inv(c2w)
    covs = covariance(g["log_scales"], g["quats"])
    uv, cov2d, z, valid = project(g["means"], covs, K, w2c, W, H)
    if uv.requires_grad:
        uv.retain_grad()
    dirs = torch.nn.functional.normalize(g["means"] - c2w[:3, 3], dim=-1)   # camera -> Gaussian
    rgb = sh_to_rgb(g["sh"], dirs, sh_degree)
    opacity = torch.sigmoid(g["opacity_logit"])
    r = radius(cov2d.detach())
    # cull Gaussians whose 3 sigma box misses the image (the CUDA code culls per tile)
    with torch.no_grad():
        inside = ((uv[:, 0] + r > 0) & (uv[:, 0] - r < W) & (uv[:, 1] + r > 0) & (uv[:, 1] - r < H))
    valid = valid & inside
    img, acc = rasterize(uv, cov2d, z, rgb, opacity, valid, W, H, bg, chunk=chunk, **kw)
    return {"image": img, "alpha": acc, "means2d": uv, "radii": torch.where(valid, r, 0 * r),
            "visible": valid}
