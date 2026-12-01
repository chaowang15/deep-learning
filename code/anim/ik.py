"""Inverse kinematics (NumPy): analytic two-bone IK, CCD, FABRIK and Jacobian methods.

Planar chains (section 9.3-9.6): joint angles theta (n,) are RELATIVE to the parent link,
link lengths l (n,), the root sits at the origin. Two-bone IK (section 9.2) is in 3D.
"""
import numpy as np


# ------------------------------------------------------------------ planar chain
def fk2d(theta, l):
    """Joint positions (n + 1, 2): p_0 = 0, p_{i+1} = p_i + l_i (cos phi_i, sin phi_i),
    phi_i = theta_0 + ... + theta_i (each angle is relative to the previous link)."""
    phi = np.cumsum(theta)
    steps = l[:, None] * np.stack([np.cos(phi), np.sin(phi)], 1)
    return np.vstack([np.zeros(2), np.cumsum(steps, 0)])


def jacobian2d(theta, l):
    """d(end effector)/d(theta_i) = z x (p_end - p_i): rotating joint i swings everything after it."""
    p = fk2d(theta, l)
    r = p[-1] - p[:-1]                                   # (n, 2) from each joint to the end
    return np.stack([-r[:, 1], r[:, 0]], 0)              # (2, n)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def ccd_step(theta, l, target, limits=None):
    """One CCD sweep, from the last joint to the root: turn joint i so that the direction
    joint -> end effector points at the target."""
    theta = theta.copy()
    for i in reversed(range(len(theta))):
        p = fk2d(theta, l)
        a, b = p[-1] - p[i], target - p[i]
        theta[i] += wrap(np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0]))
        if limits is not None:
            theta[i] = np.clip(wrap(theta[i]), -limits, limits)
    return theta


def fabrik_step(p, l, target):
    """One FABRIK iteration on joint positions p (n + 1, 2): backward pass from the target,
    forward pass from the fixed root. Each joint is put on the line to its neighbor."""
    p, root = p.copy(), p[0].copy()
    p[-1] = target
    for i in reversed(range(len(l))):                    # backward: end -> root
        d = p[i] - p[i + 1]
        p[i] = p[i + 1] + l[i] * d / np.linalg.norm(d)
    p[0] = root
    for i in range(len(l)):                              # forward: root -> end
        d = p[i + 1] - p[i]
        p[i + 1] = p[i] + l[i] * d / np.linalg.norm(d)
    return p


def positions_to_angles(p):
    d = np.diff(p, axis=0)
    phi = np.arctan2(d[:, 1], d[:, 0])
    return wrap(np.diff(np.concatenate([[0.0], phi])))


def jacobian_step(theta, l, target, method, lam=0.5, max_err=1.0):
    e = target - fk2d(theta, l)[-1]
    n = np.linalg.norm(e)
    if n > max_err:                                      # clamp the step target (Buss, sec. 6)
        e = e * max_err / n
    J = jacobian2d(theta, l)
    if method == "transpose":                            # dtheta = alpha J^T e
        JJte = J @ (J.T @ e)
        alpha = (e @ JJte) / max(JJte @ JJte, 1e-12)     # best alpha along this direction
        d = alpha * (J.T @ e)
    elif method == "pinv":                               # dtheta = J^+ e
        d = np.linalg.pinv(J) @ e
    elif method == "dls":                                # dtheta = J^T (J J^T + lam^2 I)^-1 e
        d = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(2), e)
    else:
        raise ValueError(method)
    return theta + d


def solve(theta0, l, target, method, iters=100, tol=1e-3, **kw):
    """Run one solver; returns final angles and the end-effector error after each iteration."""
    theta, errs = theta0.copy(), []
    p = fk2d(theta, l)
    for _ in range(iters):
        if method == "ccd":
            theta = ccd_step(theta, l, target, kw.get("limits"))
        elif method == "fabrik":
            p = fabrik_step(p, l, target)
            theta = positions_to_angles(p)
        else:
            theta = jacobian_step(theta, l, target, method, **kw)
        errs.append(np.linalg.norm(fk2d(theta, l)[-1] - target))
        if errs[-1] < tol:
            break
    return theta, np.array(errs)


# ------------------------------------------------------------------ analytic two-bone IK (3D)
def two_bone_ik(root, target, la, lb, pole):
    """Hip/shoulder at root, bone lengths la, lb. Returns the middle joint (knee / elbow)
    and the end position. Law of cosines gives the angle at the root; the pole point picks the bending
    plane (the knee points toward the pole)."""
    d = target - root
    dist = np.clip(np.linalg.norm(d), abs(la - lb) + 1e-9, la + lb - 1e-9)   # reachable range
    u = d / np.linalg.norm(d)
    cos_a = (la ** 2 + dist ** 2 - lb ** 2) / (2 * la * dist)                  # angle at root
    v = pole - root
    v = v - (v @ u) * u                                  # component of the pole normal to u
    v = v / np.linalg.norm(v)
    mid = root + la * (cos_a * u + np.sqrt(max(1 - cos_a ** 2, 0)) * v)
    return mid, root + dist * u
