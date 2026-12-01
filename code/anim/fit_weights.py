"""Section 4.5: fit skin weights from example poses (NumPy, about a second).

Known: the bind-pose mesh, the skeleton and the bone transforms of every example pose.
Unknown: the weights. For one vertex, LBS is linear in its weights, so fitting them is a tiny
least-squares problem with the constraints w >= 0, sum w = 1, solved exactly per vertex.
Case A: the examples come from LBS with the true weights (plus noise): the weights are recovered.
Case B: the examples come from DQS (a deformation LBS cannot produce): the best LBS weights
        barely beat the true ones -- the remaining error is not a weight problem.

    python fit_weights.py      # -> assets/3d-animation/fit_weights.png, fit_weights.json
"""
from itertools import combinations

from figstyle import C, dump, plt, save   # first: it limits BLAS threads before numpy loads
import numpy as np
from rig import Skeleton, axis_angle, inv_T
from skinning import cylinder, dqs, lbs, smoothstep_weights

rng = np.random.default_rng(0)
L = 6.0
V, F, (NL, NA) = cylinder(L, 0.5, n_len=91, n_around=32)
W_true = smoothstep_weights(V[:, 0], [2.0, 4.0], 1.2)          # (N, 3)
skel = Skeleton(["b0", "b1", "b2"], [-1, 0, 1], [[0, 0, 0], [2, 0, 0], [2, 0, 0]])
B_inv = inv_T(skel.bind())


def random_pose():
    rot = [np.eye(3)]
    for _ in range(2):                                          # joints 1 and 2: bend + twist
        a = rng.uniform(0, np.pi)
        Rb = axis_angle([0, np.cos(a), np.sin(a)], rng.uniform(-np.pi / 2, np.pi / 2))
        rot.append(Rb @ axis_angle([1, 0, 0], rng.uniform(-np.pi / 3, np.pi / 3)))
    return skel.fk(np.stack(rot)) @ B_inv                      # (3, 4, 4) skinning matrices


train = [random_pose() for _ in range(12)]
test = [random_pose() for _ in range(12)]


def fit_weights(V, Ms, targets):
    """min_w sum_p |sum_j w_j M_pj v - y_p|^2  s.t. w >= 0, sum w = 1, for every vertex.
    Try every support set S (active-set enumeration; fine for a few bones), solve the
    equality-constrained problem on S in closed form, keep the best feasible solution."""
    Vh = np.c_[V, np.ones(len(V))]
    X = np.einsum("pjab,nb->pnja", np.stack(Ms), Vh)[..., :3]  # (P, N, J, 3): M_pj v
    Y = np.stack(targets)                                       # (P, N, 3)
    G = np.einsum("pnia,pnja->nij", X, X)                       # (N, J, J) Gram matrix
    h = np.einsum("pnja,pna->nj", X, Y)                         # (N, J)
    J = G.shape[1]
    best_w, best_f = np.zeros((len(V), J)), np.full(len(V), np.inf)
    for k in range(1, J + 1):
        for S in combinations(range(J), k):
            S = list(S)
            Gs, hs = G[:, S][:, :, S], h[:, S]
            # KKT system of: min w^T G w - 2 h^T w  s.t.  1^T w = 1
            K = np.zeros((len(V), k + 1, k + 1))
            K[:, :k, :k], K[:, :k, k], K[:, k, :k] = Gs + 1e-12 * np.eye(k), 1, 1
            rhs = np.concatenate([hs, np.ones((len(V), 1))], 1)
            w = np.linalg.solve(K, rhs[..., None])[:, :k, 0]
            f = np.einsum("ni,nij,nj->n", w, Gs, w) - 2 * (hs * w).sum(1)
            ok = (w >= -1e-12).all(1) & (f < best_f)
            best_f[ok] = f[ok]
            full = np.zeros((ok.sum(), J))
            full[:, S] = w[ok]
            best_w[ok] = np.clip(full, 0, None)
    return best_w


def rmse(A, B):
    return float(np.sqrt(((A - B) ** 2).sum(-1).mean()))


res = {}
# case A: LBS examples with a little noise (sigma = 0.002, the cylinder radius is 0.5)
noisy = [lbs(V, W_true, M) + rng.normal(0, 0.002, V.shape) for M in train]
W_a = fit_weights(V, train, noisy)
res["A"] = dict(weight_mae=float(np.abs(W_a - W_true).mean()),
                weight_max=float(np.abs(W_a - W_true).max()),
                test_rmse=float(np.mean([rmse(lbs(V, W_a, M), lbs(V, W_true, M)) for M in test])))
# case B: DQS examples, fit LBS weights
dq_train = [dqs(V, W_true, M) for M in train]
W_b = fit_weights(V, train, dq_train)
res["B"] = dict(
    train_true=float(np.mean([rmse(lbs(V, W_true, M), Y) for M, Y in zip(train, dq_train)])),
    train_fitted=float(np.mean([rmse(lbs(V, W_b, M), Y) for M, Y in zip(train, dq_train)])),
    test_true=float(np.mean([rmse(lbs(V, W_true, M), dqs(V, W_true, M)) for M in test])),
    test_fitted=float(np.mean([rmse(lbs(V, W_b, M), dqs(V, W_true, M)) for M in test])),
    weight_mae=float(np.abs(W_b - W_true).mean()))
for k, v in res.items():
    print(k, {a: round(b, 5) for a, b in v.items()})
dump(res, "fit_weights.json")


def per_ring(E):
    return E[:NL * NA].reshape(NL, NA).mean(1)


ring_x = V[:NL * NA].reshape(NL, NA, 3)[:, 0, 0]
fig, ax = plt.subplots(1, 2, figsize=(10, 2.9))
for j, col in enumerate([C["gt"], C["aux"], C["lbs"]]):
    ax[0].plot(ring_x, per_ring(W_true[:, j]), color=col, lw=3, alpha=0.35, label=f"真实 w{j}")
    ax[0].plot(ring_x, per_ring(W_a[:, j]), color=col, lw=1.0, ls="--", label=f"拟合 w{j}")
ax[0].set_xlabel("沿圆柱的位置 x")
ax[0].set_ylabel("权重（每圈平均）")
ax[0].set_title("情形 A：示例由 LBS 生成", fontsize=10)
ax[0].legend(frameon=False, fontsize=7, ncol=3, loc="center")
err_t = np.mean([np.linalg.norm(lbs(V, W_true, M) - dqs(V, W_true, M), axis=1) for M in test], 0)
err_f = np.mean([np.linalg.norm(lbs(V, W_b, M) - dqs(V, W_true, M), axis=1) for M in test], 0)
ax[1].plot(ring_x, per_ring(err_t), color=C["gt"], label="LBS + 真实权重")
ax[1].plot(ring_x, per_ring(err_f), color=C["lbs"], ls="--", label="LBS + 拟合的权重")
for xj in (2, 4):
    ax[1].axvline(xj, color=C["ref"], ls=":", lw=1)
ax[1].set_xlabel("沿圆柱的位置 x")
ax[1].set_ylabel("和 DQS 结果的距离")
ax[1].set_title("情形 B：示例由 DQS 生成（测试姿态）", fontsize=10)
ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
save(fig, "fit_weights.png")
