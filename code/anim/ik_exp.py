"""Experiment of section 9.7: IK solvers on the same planar 4-link chain. About 2 s.

    python ik_exp.py      # -> assets/3d-animation/ik_*.png, ik.json
"""
import time

from figstyle import C, dump, plt, save   # first: it limits BLAS threads before numpy loads
import numpy as np
from ik import fk2d, solve

rng = np.random.default_rng(0)
l = np.ones(4)                                           # 4 links of length 1, reach 4
theta0 = np.full(4, np.radians(15.0))                    # slightly curled start pose
METHODS = [("ccd", "CCD", {}), ("fabrik", "FABRIK", {}),
           ("transpose", "雅可比转置", {}), ("pinv", "伪逆", {}),
           ("dls", "阻尼最小二乘 λ=0.5", {"lam": 0.5}),
           ("ccd", "CCD + 关节限制 ±60°", {"limits": np.radians(60)})]
COLORS = ["#d1495b", "#00798c", "#edae49", "#8e7dbe", "#30638e", "#9a6b4f"]
ITERS, TOL = 50, 1e-3


def sample(n, rmin, rmax):
    r = np.sqrt(rng.uniform(rmin ** 2, rmax ** 2, n))
    a = rng.uniform(-np.pi, np.pi, n)
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


reach, far = sample(40, 0.5, 3.8), sample(20, 4.5, 5.5)
res = {}
curves = {}
for (m, name, kw) in METHODS:
    its, ok, errs_r, t0 = [], [], [], time.perf_counter()
    n_it = 0
    for tgt in reach:
        _, e = solve(theta0, l, tgt, m, ITERS, TOL, **kw)
        n_it += len(e)
        ok.append(e[-1] < TOL)
        its.append(len(e) if e[-1] < TOL else np.nan)
        errs_r.append(np.pad(e, (0, ITERS - len(e)), constant_values=e[-1]))
    dt = (time.perf_counter() - t0) / n_it
    # unreachable targets: the best possible error is |target| - 4; also measure jitter
    gap, jit = [], []
    for tgt in far:
        th, e = solve(theta0, l, tgt, m, ITERS, 0.0, **kw)
        gap.append(e[-1] - (np.linalg.norm(tgt) - l.sum()))
        jit.append(np.abs(np.diff(e[-10:])).max())
    res[name] = dict(success=float(np.mean(ok)), median_iters=float(np.nanmedian(its)),
                     p90_iters=float(np.nanpercentile(its, 90)) if np.any(ok) else None,
                     us_per_iter=dt * 1e6, far_gap=float(np.median(gap)),
                     far_jitter=float(np.median(jit)))
    curves[name] = np.median(np.array(errs_r), 0)
    r = res[name]
    print(f"{name:14s} success {r['success']:.2f}  median iters {r['median_iters']:5.1f}  "
          f"p90 {r['p90_iters']}  {r['us_per_iter']:.0f} us/iter  "
          f"far gap {r['far_gap']:.4f} jitter {r['far_jitter']:.2e}")
res["curves"] = {k: v.tolist() for k, v in curves.items()}
dump(res, "ik.json")

# convergence curves
fig, ax = plt.subplots(1, 1, figsize=(6.4, 3.4))
for (m, name, kw), col in zip(METHODS, COLORS):
    ax.semilogy(np.arange(1, ITERS + 1), np.maximum(curves[name], 1e-6), color=col, label=name)
ax.axhline(TOL, color=C["ref"], ls=":", lw=1)
ax.set_xlabel("迭代次数")
ax.set_ylabel("末端误差（中位数）")
ax.set_xlim(1, ITERS)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
save(fig, "ik_convergence.png")

# final poses for one reachable and one unreachable target
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, tgt, title in [(axs[0], np.array([1.0, 2.5]), "目标可达 (1, 2.5)"),
                       (axs[1], np.array([3.5, 3.0]), "目标不可达 (3.5, 3)，距离 4.61 > 4")]:
    for (m, name, kw), col in zip(METHODS[:5], COLORS):
        th, e = solve(theta0, l, tgt, m, ITERS, TOL if title.startswith("目标可达") else 0, **kw)
        p = fk2d(th, l)
        ax.plot(p[:, 0], p[:, 1], "-o", color=col, ms=3, lw=1.6, label=f"{name}（{len(e)} 次）")
    p0 = fk2d(theta0, l)
    ax.plot(p0[:, 0], p0[:, 1], "-", color="#c0c4cc", lw=1, label="初始姿态")
    ax.plot(*tgt, "*", color="#202124", ms=12)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
axs[0].set_xlim(-1.5, 4.3); axs[0].set_ylim(-1.0, 3.3)
axs[1].set_xlim(-0.5, 4.3); axs[1].set_ylim(-1.0, 3.5)
fig.tight_layout()
save(fig, "ik_poses.png")
