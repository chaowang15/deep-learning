"""2D toy for the 3D generation overview: SDS and particle VSD against an analytic diffusion prior.

The "diffusion model" is exact: the data are a 2D Gaussian mixture, so every noisy marginal p_t is
again a Gaussian mixture and its score (hence the noise prediction eps_hat) has a closed form.
The "renderer" is the identity, g(theta) = theta, as in the 2D experiment of ProlificDreamer.

    python toy2d.py check    # numerical checks, < 1 s
    python toy2d.py run      # all settings -> assets/3dgen-overview/toy2d.json, a few seconds
    python figs.py           # figures from the json

NumPy only.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "assets", "3dgen-overview")

# ---------- the prior: class A is the prompt y, class B is "everything else" ----------
ANG = np.deg2rad([90.0, 210.0, 330.0])
MU_A = 1.6 * np.stack([np.cos(ANG), np.sin(ANG)], 1)          # three modes on a ring
PI_A = np.array([0.5, 0.3, 0.2])
S_A = 0.3
MU_B = np.zeros((1, 2))
PI_B = np.array([1.0])
S_B = 0.5


def alpha_sigma(t):
    """Cosine VP schedule, t in [0, 1], t = 0 is data: x_t = alpha x_0 + sigma eps."""
    return np.cos(0.5 * np.pi * t), np.sin(0.5 * np.pi * t)


def mixture(mu, pi, s):
    return {"mu": np.asarray(mu, float), "pi": np.asarray(pi, float), "s": np.asarray(s, float)}


PRIOR_C = mixture(MU_A, PI_A, [S_A] * 3)                                   # p(x | y)
PRIOR_U = mixture(np.concatenate([MU_A, MU_B]),                            # p(x) = (A + B) / 2
                  np.concatenate([0.5 * PI_A, 0.5 * PI_B]), [S_A] * 3 + [S_B])


def log_prob_t(x, mix, a, s):
    """log p_t(x) and its gradient for a Gaussian mixture data distribution.
    x: (N, 2); a, s: alpha_t, sigma_t, scalars or (N,). Each component becomes
    N(a mu_k, (a^2 s_k^2 + s^2) I)."""
    a = np.broadcast_to(np.asarray(a, float), (len(x),))[:, None]
    s = np.broadcast_to(np.asarray(s, float), (len(x),))[:, None]
    var = a ** 2 * mix["s"][None, :] ** 2 + s ** 2                        # (N, K)
    d = x[:, None, :] - a[:, :, None] * mix["mu"][None]                   # (N, K, 2)
    logc = np.log(mix["pi"])[None] - (d ** 2).sum(-1) / (2 * var) - np.log(2 * np.pi * var)
    m = logc.max(1, keepdims=True)
    w = np.exp(logc - m)
    lp = m[:, 0] + np.log(w.sum(1))
    r = w / w.sum(1, keepdims=True)                                       # responsibilities
    grad = -(r[:, :, None] * d / var[:, :, None]).sum(1)
    return lp, grad


def eps_hat(x, a, s, w_cfg):
    """Noise prediction of the exact model, eps = -sigma * score, with CFG
    eps_u + w (eps_c - eps_u); w = 1 is plain conditional."""
    s_col = np.broadcast_to(np.asarray(s, float), (len(x),))[:, None]
    _, gc = log_prob_t(x, PRIOR_C, a, s)
    _, gu = log_prob_t(x, PRIOR_U, a, s)
    eu, ec = -s_col * gu, -s_col * gc
    return eu + w_cfg * (ec - eu)


def eps_particles(x, theta, a, s, h):
    """Noise prediction of the particles' own distribution q_t: the particles theta_j with a
    Gaussian kernel of width h, noised to time t. Plays the role of VSD's LoRA, trained to
    perfection. With one particle and h = 0 it is exactly the injected noise (SDS)."""
    n = len(theta)
    mix = mixture(theta, np.full(n, 1.0 / n), np.full(n, h))
    s_col = np.broadcast_to(np.asarray(s, float), (len(x),))[:, None]
    return -s_col * log_prob_t(x, mix, a, s)[1]


def optimize(method, w_cfg, n=128, steps=1500, lr=(0.05, 0.002), h=0.1, n_eps=2,
             t_range=(0.02, 0.98), seed=0, init=None, keep=()):
    """SDS: every particle is an independent 3D object. VSD: the particles are samples of one
    distribution, and eps_phi is the score of that distribution.
    Update: theta <- theta - lr * alpha_t * (eps_hat(x_t) - eps_ref), x_t = alpha theta + sigma eps,
    t ~ U(t_range) per particle, averaged over n_eps noise draws. lr decays geometrically."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-2.5, 2.5, (n, 2)) if init is None else np.array(init, float)
    n = len(theta)
    traj = {}
    for k in range(steps):
        eta = lr[0] * (lr[1] / lr[0]) ** (k / max(steps - 1, 1))
        g = np.zeros_like(theta)
        frozen = theta.copy()                      # eps_phi sees the particles, stop-gradient
        for _ in range(n_eps):
            t = rng.uniform(*t_range, n)
            a, s = alpha_sigma(t)
            eps = rng.standard_normal((n, 2))
            x_t = a[:, None] * theta + s[:, None] * eps
            e_pre = eps_hat(x_t, a, s, w_cfg)
            if method == "sds":
                e_ref = eps
            else:
                e_ref = eps_particles(x_t, frozen, a, s, h)
            g += a[:, None] * (e_pre - e_ref)
        theta = theta - eta * g / n_eps
        if k in keep:
            traj[k] = theta.copy()
    return theta, traj


# ---------- metrics ----------
def sample_prior(n, rng):
    k = rng.choice(3, n, p=PI_A)
    return MU_A[k] + S_A * rng.standard_normal((n, 2))


def energy_distance(x, y):
    def md(a, b):
        return np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).mean()
    return 2 * md(x, y) - md(x, x) - md(y, y)


def metrics(theta, ref):
    d = np.sqrt(((theta[:, None] - MU_A[None]) ** 2).sum(-1))           # (N, 3)
    k = d.argmin(1)
    near = d.min(1)
    frac = [float((k == j).mean()) for j in range(3)]
    spread = [float(np.sqrt(((theta[k == j] - theta[k == j].mean(0)) ** 2).sum(1).mean() / 2))
              if (k == j).sum() > 1 else 0.0 for j in range(3)]
    radial = np.sqrt((theta ** 2).sum(1)) - 1.6                         # >0: pushed outward
    lp, _ = log_prob_t(theta, PRIOR_C, 1.0, 0.0)
    return {
        "mode_frac": frac,                                # share of particles nearest each mode
        "within_std": spread,                             # per-axis std around each mode (true 0.3)
        "mean_dist_to_mode": float(near.mean()),
        "mean_radial_offset": float(radial.mean()),       # ring radius is 1.6
        "frac_off_support": float((near > 3 * S_A).mean()),
        "mean_logp": float(lp.mean()),
        "energy_dist": float(energy_distance(theta, ref)),
    }


N = 128
# A small blob at the origin, like the density blob a NeRF starts from; the same for every setting.
INIT_BLOB = np.random.default_rng(5).normal(0.0, 0.05, (N, 2))
INIT_UNIFORM = np.random.default_rng(6).uniform(-2.5, 2.5, (N, 2))
# name: (method, w, extra kwargs)
SETTINGS = {
    "sds_w1": ("sds", 1.0, {}),
    "sds_w7.5": ("sds", 7.5, {}),
    "sds_w30": ("sds", 30.0, {}),
    "sds_w100": ("sds", 100.0, {}),
    "sds_w1_tmax0.5": ("sds", 1.0, {"t_range": (0.02, 0.5)}),
    "vsd_w1": ("vsd", 1.0, {}),
    "vsd_w7.5": ("vsd", 7.5, {}),
    "vsd_w1_uniform": ("vsd", 1.0, {"init": INIT_UNIFORM}),
}
W_SWEEP = {"sds": [1, 2, 4, 7.5, 15, 30, 60, 100], "vsd": [1, 2, 4, 7.5]}


def show(name, r):
    print(f"{name:15s} {r['seconds']:5.2f}s modes {np.round(r['mode_frac'], 3)} "
          f"std {np.round(r['within_std'], 3)} radial {r['mean_radial_offset']:+.3f} "
          f"off {r['frac_off_support']:.3f} logp {r['mean_logp']:.2f} ED {r['energy_dist']:.3f}")


def run():
    os.makedirs(OUT, exist_ok=True)
    ref = sample_prior(2000, np.random.default_rng(123))
    res = {"config": {"n": N, "steps": 1500, "lr": [0.05, 0.002], "h": 0.1, "n_eps": 2,
                      "t_range": [0.02, 0.98], "schedule": "cosine VP",
                      "mu_A": MU_A.round(4).tolist(), "pi_A": PI_A.tolist(), "s_A": S_A,
                      "s_B": S_B, "init": "N(0, 0.05^2 I) blob unless stated",
                      "energy_dist_ref_samples": 2000},
           "reference": metrics(sample_prior(N, np.random.default_rng(7)), ref),
           "runs": {}, "sweep": {}}
    show("reference", {"seconds": 0.0, **res["reference"]})
    t_all = time.time()
    for name, (method, w, kw) in SETTINGS.items():
        kw = dict(kw)
        init = kw.pop("init", INIT_BLOB)
        t0 = time.time()
        theta, _ = optimize(method, w, init=init, **kw)
        r = {"method": method, "w": w, "seconds": round(time.time() - t0, 2), **metrics(theta, ref)}
        show(name, r)
        res["runs"][name] = {**r, "final": theta.round(4).tolist()}
    for method, ws in W_SWEEP.items():
        rows = []
        for w in ws:
            key = f"{method}_w{w:g}"
            if key in res["runs"]:
                r = res["runs"][key]
            else:
                theta, _ = optimize(method, float(w), init=INIT_BLOB)
                r = metrics(theta, ref)
            rows.append({"w": w, "mean_radial_offset": r["mean_radial_offset"],
                         "within_std": float(np.mean(r["within_std"])),
                         "frac_off_support": r["frac_off_support"],
                         "energy_dist": r["energy_dist"]})
        res["sweep"][method] = rows
    res["total_seconds"] = round(time.time() - t_all, 1)
    print("total", res["total_seconds"], "s")
    with open(os.path.join(OUT, "toy2d.json"), "w") as f:
        json.dump(res, f, indent=1)


# ---------- checks ----------
def check():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 2))
    a, s = alpha_sigma(np.array([0.1, 0.3, 0.5, 0.7, 0.9]))
    # 1. analytic gradient of log p_t == finite differences
    for mix in (PRIOR_C, PRIOR_U):
        _, g = log_prob_t(x, mix, a, s)
        fd = np.zeros_like(x)
        for i in range(2):
            dx = np.zeros(2)
            dx[i] = 1e-5
            fd[:, i] = (log_prob_t(x + dx, mix, a, s)[0] - log_prob_t(x - dx, mix, a, s)[0]) / 2e-5
        assert np.abs(g - fd).max() < 1e-6, np.abs(g - fd).max()
    # 2. w = 1 gives the conditional prediction, w = 0 the unconditional one
    ec = -s[:, None] * log_prob_t(x, PRIOR_C, a, s)[1]
    eu = -s[:, None] * log_prob_t(x, PRIOR_U, a, s)[1]
    assert np.allclose(eps_hat(x, a, s, 1.0), ec) and np.allclose(eps_hat(x, a, s, 0.0), eu)
    # 3. Tweedie: for one Gaussian, eps_hat is the posterior mean of the noise
    mix = mixture([[1.0, -0.5]], [1.0], [0.4])
    t = 0.4
    a1, s1 = alpha_sigma(t)
    x0 = np.array([1.0, -0.5]) + 0.4 * rng.standard_normal((1000000, 2))
    eps = rng.standard_normal((1000000, 2))
    xt = a1 * x0 + s1 * eps
    q = np.array([[1.2, -0.3]])
    near = np.sqrt(((xt - q) ** 2).sum(1)) < 0.05
    e_mc = eps[near].mean(0)
    e_an = -s1 * log_prob_t(q, mix, a1, s1)[1][0]
    assert np.abs(e_mc - e_an).max() < 0.05, (e_mc, e_an)
    # 4. one particle with h = 0: VSD's eps_phi is exactly the injected noise, so VSD == SDS
    theta = np.array([[0.3, -0.7]])
    e = rng.standard_normal((1, 2))
    xt = a1 * theta + s1 * e
    assert np.allclose(eps_particles(xt, theta, a1, s1, 0.0), e)
    th1, _ = optimize("sds", 7.5, steps=200, seed=3, init=theta)
    th2, _ = optimize("vsd", 7.5, steps=200, seed=3, init=theta, h=0.0)
    assert np.abs(th1 - th2).max() < 1e-12
    # 5. a mode center of an isolated Gaussian is a fixed point of the expected SDS gradient
    mix = mixture([[2.0, 0.0]], [1.0], [0.5])
    tt = np.linspace(0.02, 0.98, 2001)
    a2, s2 = alpha_sigma(tt)
    th = np.tile([[2.0, 0.0]], (len(tt), 1))
    v = a2 ** 2 * 0.25 + s2 ** 2
    mean_eps = s2[:, None] * a2[:, None] * (th - np.array([2.0, 0.0])) / v[:, None]
    assert np.abs(mean_eps).max() < 1e-12
    # 6. the worked example in the post (1D, written in 2D with a zero second coordinate)
    mix = mixture([[2.0, 0.0]], [1.0], [0.5])
    xt = np.array([[0.8 * 0.0 + 0.6 * 0.5, 0.0]])
    eh = -0.6 * log_prob_t(xt, mix, 0.8, 0.6)[1][0, 0]
    assert abs(eh - (-1.5)) < 1e-12, eh
    print("all checks passed")


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
