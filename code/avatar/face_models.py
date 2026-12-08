"""Face / body representation basics for talking heads: CPU checks in a few seconds (NumPy only).

Part 1  2D similarity alignment (Umeyama / Procrustes): SVD form == complex-number closed form,
        exact recovery of a known transform, reflection guard, the hand-computed example.
Part 2  a SYNTHETIC toy 3DMM (no BFM / FLAME data): a face-like point set, 200 random identities
        from smooth deformation factors, PCA basis and eigenvalues, the Gaussian prior on coefficients.
Part 3  landmark fitting: closed-form ridge / MAP solution under a weak-perspective camera,
        lambda sweep (landmark residual vs dense 3D error), alternating pose / shape optimisation.
Part 4  jaw opening: joint rotation (arc) vs linear blendshape (chord), with the 15 deg example.

Run: /Users/chaowang/Develop/venv_aas/bin/python code/avatar/face_models.py
Writes assets/talking-head-basics/{toy_3dmm_pca.png, landmark_fit_lambda.png, jaw_arc_vs_chord.png}
"""
import os

import numpy as np

OUT_DIR = "assets/talking-head-basics"
rng = np.random.default_rng(0)


# ============================================================ Part 1: 2D similarity alignment
def umeyama_2d(src, dst):
    """最小二乘相似变换：dst ≈ s R src + t。src, dst: (N, 2)，返回 s, R(2x2), t(2,)。"""
    mu_x, mu_y = src.mean(0), dst.mean(0)
    xc, yc = src - mu_x, dst - mu_y                  # 第 1 步：中心化，平移和 (s, R) 解耦
    var_x = (xc ** 2).sum() / len(src)               # 源点的平均平方半径
    cov = yc.T @ xc / len(src)                       # 2x2 互协方差 Σ_yx
    U, D, Vt = np.linalg.svd(cov)
    S = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])  # det=-1 时翻转最后一维，排除镜像
    R = U @ S @ Vt                                   # 第 2 步：旋转
    s = np.trace(np.diag(D) @ S) / var_x             # 第 3 步：尺度
    t = mu_y - s * R @ mu_x                          # 第 4 步：平移
    return s, R, t


def similarity_complex(src, dst):
    """同一个问题的二维闭式解：把点看成复数，dst ≈ c·src + t，c = s·e^{iθ}。"""
    z = (src - src.mean(0)) @ np.array([1, 1j])     # 中心化后的复数坐标
    w = (dst - dst.mean(0)) @ np.array([1, 1j])
    c = (np.conj(z) * w).sum() / (np.abs(z) ** 2).sum()   # 复数最小二乘
    a, b = c.real, c.imag                            # a = Σ x·y / Σ|x|²，b = Σ x×y / Σ|x|²
    s, theta = np.hypot(a, b), np.arctan2(b, a)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    t = dst.mean(0) - s * R @ src.mean(0)
    return s, R, t


# InsightFace / ArcFace 常用的 112x112 五点模板：左眼、右眼、鼻尖、左嘴角、右嘴角（像素）
ARCFACE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]])


def rot2(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def check_alignment():
    # (1) 手算例子：s=2，θ=90°，t=(3,1)
    src = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    dst = np.array([[3.0, -1.0], [3.0, 3.0], [-1.0, 1.0]])
    s, R, t = umeyama_2d(src, dst)
    assert np.isclose(s, 2.0) and np.allclose(R, rot2(90)) and np.allclose(t, [3, 1])
    # (2) 随机已知变换 + 噪声：SVD 解与复数闭式解一致，且接近真值
    s0, R0, t0 = 0.37, rot2(-23.0), np.array([12.0, -4.0])
    pts = rng.uniform(100, 300, (5, 2))                      # 原图里的 5 个点（像素）
    obs = (s0 * (R0 @ pts.T)).T + t0 + rng.normal(0, 0.3, (5, 2))
    s1, R1, t1 = umeyama_2d(pts, obs)
    s2, R2, t2 = similarity_complex(pts, obs)
    assert np.isclose(s1, s2) and np.allclose(R1, R2) and np.allclose(t1, t2)
    assert abs(s1 - s0) < 0.01 and np.allclose(R1, R0, atol=0.02)
    # (3) 镜像的点集：结果仍是 det=+1 的旋转
    s3, R3, _ = umeyama_2d(pts, pts * np.array([-1.0, 1.0]))
    assert np.isclose(np.linalg.det(R3), 1.0)
    # (4) 把一张“大图”里的五点对齐到 ArcFace 模板，残差只来自检测噪声
    face5 = (rot2(15) @ (ARCFACE_112 * 2.5).T).T + np.array([400.0, 220.0])
    face5 += rng.normal(0, 1.0, face5.shape)
    s4, R4, t4 = umeyama_2d(face5, ARCFACE_112)
    res = np.linalg.norm((s4 * (R4 @ face5.T)).T + t4 - ARCFACE_112, axis=1)
    assert abs(s4 - 0.4) < 0.01 and res.max() < 1.5
    print(f"[1] Umeyama: hand example s={s:.3f}, theta={np.degrees(np.arctan2(R[1, 0], R[0, 0])):.1f} deg,"
          f" t={t}; SVD == complex form; template residual max {res.max():.2f} px")


# ============================================================ Part 2: synthetic toy 3DMM
def base_face(n_grid=41):
    """一个像脸的点集（单位 cm）：椭圆形正面 + 鼻子隆起 + 眼窝 + 嘴部。返回 (n, 3) 和网格坐标。"""
    u, v = np.meshgrid(np.linspace(-1, 1, n_grid), np.linspace(-1.25, 1.1, n_grid))
    keep = (u / 1.0) ** 2 + (v / np.where(v < 0, 1.25, 1.1)) ** 2 <= 1.0
    u, v = u[keep], v[keep]
    z = np.sqrt(np.clip(1 - 0.55 * u ** 2 - 0.25 * v ** 2, 0, None))
    z += 0.35 * np.exp(-(u ** 2 / 0.02 + (v + 0.05) ** 2 / 0.08))       # 鼻子
    z -= 0.12 * np.exp(-((np.abs(u) - 0.38) ** 2 + (v - 0.33) ** 2) / 0.015)  # 眼窝
    z += 0.05 * np.exp(-(u ** 2 / 0.08 + (v + 0.55) ** 2 / 0.01))       # 嘴唇
    pts = np.stack([7.0 * u, 8.0 * v, 5.0 * z], 1)                       # 约 14 cm 宽
    return pts, u, v


def landmark_ids(u, v):
    """在网格上取 15 个语义点（眉、眼角、鼻、嘴、下巴、脸颊轮廓）的最近顶点。"""
    targets = [(-0.45, 0.62), (0.45, 0.62), (-0.6, 0.33), (-0.18, 0.33), (0.18, 0.33), (0.6, 0.33),
               (0.0, -0.02), (0.0, -0.22), (-0.32, -0.55), (0.32, -0.55), (0.0, -0.46), (0.0, -0.64),
               (0.0, -1.2), (-0.85, -0.35), (0.85, -0.35)]
    return np.array([np.argmin((u - a) ** 2 + (v - b) ** 2) for a, b in targets])


def identity_factors(pts, u, v):
    """生成身份差异的 10 个平滑形变场（每个是 (n,3) 的位移）和各自的标准差。"""
    x, y, z = pts.T
    one = np.ones_like(x)
    fields = [
        np.stack([x, 0 * x, 0 * x], 1),                                   # 脸宽
        np.stack([0 * x, y, 0 * x], 1),                                   # 脸长
        np.stack([0 * x, 0 * x, z - z.mean()], 1),                        # 脸的纵深
        np.stack([0 * x, 0 * x, np.exp(-(u ** 2 / 0.02 + (v + 0.05) ** 2 / 0.08))], 1),  # 鼻高
        np.stack([x * (v < 0) * (-v), 0 * x, 0 * x], 1),                  # 下颌宽
        np.stack([np.sign(u) * np.exp(-((np.abs(u) - 0.38) ** 2 + (v - 0.33) ** 2) / 0.03), 0 * x, 0 * x], 1),  # 眼距
        np.stack([0 * x, np.minimum(v + 0.5, 0), 0 * x], 1),              # 下巴长度
        np.stack([0 * x, 0 * x, np.exp(-((np.abs(u) - 0.55) ** 2 + (v + 0.2) ** 2) / 0.05)], 1),  # 脸颊饱满
        np.stack([0 * x, 0 * x, np.maximum(v - 0.4, 0) * one], 1),        # 额头倾斜
        np.stack([0.3 * y * u, 0 * x, 0 * x], 1),                         # 上下不对称的“梨形”
    ]
    sigma = np.array([0.08, 0.07, 0.10, 0.5, 0.10, 0.25, 1.2, 0.35, 1.5, 0.15])
    return np.stack(fields), sigma


def sample_identities(m, mean_pts, fields, sigma, noise=0.02):
    """m 个合成“扫描”：均值 + 随机组合的形变场 + 小的逐点噪声。已经稠密对应，展平成 (m, 3n)。"""
    coef = rng.normal(0, 1, (m, len(sigma))) * sigma
    shapes = mean_pts[None] + np.einsum("mk,knd->mnd", coef, fields)
    shapes += rng.normal(0, noise, shapes.shape)
    return shapes.reshape(m, -1)


def build_pca(S, k):
    """S: (m, 3n) 个已对应的形状。返回均值 (3n,)、基 U (3n, k)、特征值 lam (k,)、全部特征值。"""
    mean = S.mean(0)
    X = S - mean                                     # 中心化，(m, 3n)
    # 3n >> m 时对 X 做薄 SVD：X = W D Vt，协方差 X^T X / m 的特征向量是 Vt 的行，特征值是 D^2 / m
    _, D, Vt = np.linalg.svd(X, full_matrices=False)
    lam_all = D ** 2 / len(S)
    return mean, Vt[:k].T, lam_all[:k], lam_all


# ============================================================ Part 3: landmark fitting
def weak_perspective(X, s, R, t):
    """X: (L, 3) 三维点 → (L, 2) 像素：p = s Π R X + t。"""
    return s * (X @ R.T)[:, :2] + t


def euler_R(yaw, pitch=0.0):
    a, b = np.deg2rad(yaw), np.deg2rad(pitch)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return Ry @ Rx


def fit_shape_ridge(q, mean, U, lam, lm, s, R, t, reg):
    """固定姿态，闭式岭回归：c* = (A^T A + reg Λ^{-1})^{-1} A^T (q - b0)。q: (L, 2) 观测关键点。"""
    L, k = len(lm), U.shape[1]
    rows = (3 * lm[:, None] + np.arange(3)).ravel()    # 关键点顶点在 3n 维向量里的行号
    U_l = U[rows].reshape(L, 3, k)                     # (L, 3, k)
    P = s * R[:2]                                      # (2, 3) = s Π R
    A = np.einsum("ij,ljk->lik", P, U_l).reshape(2 * L, k)           # (2L, k)
    b0 = weak_perspective(mean[rows].reshape(L, 3), s, R, t).ravel()  # 均值脸的投影 + 平移
    r = q.ravel() - b0
    return np.linalg.solve(A.T @ A + reg * np.diag(1.0 / lam), A.T @ r)


def fit_pose(q, X):
    """固定形状，估计弱透视姿态：先解 2x3 仿射，再投影到“尺度 × 正交行”。"""
    qc, Xc = q - q.mean(0), X - X.mean(0)
    M = np.linalg.lstsq(Xc, qc, rcond=None)[0].T       # (2, 3)，qc ≈ Xc M^T
    Uu, D, Vt = np.linalg.svd(M, full_matrices=False)
    r12 = Uu @ Vt                                      # 最近的两行正交矩阵
    R = np.vstack([r12, np.cross(r12[0], r12[1])])
    s = D.mean()
    t = q.mean(0) - s * (X.mean(0) @ R.T)[:2]
    return s, R, t


def fit_alternating(q, mean, U, lam, lm, reg, iters=10):
    c = np.zeros(U.shape[1])
    hist = []
    for _ in range(iters):
        X = (mean + U @ c).reshape(-1, 3)[lm]
        s, R, t = fit_pose(q, X)                               # 步骤 1：形状固定，解姿态
        c = fit_shape_ridge(q, mean, U, lam, lm, s, R, t, reg)  # 步骤 2：姿态固定，解形状
        X = (mean + U @ c).reshape(-1, 3)[lm]
        hist.append(np.sqrt(((weak_perspective(X, s, R, t) - q) ** 2).sum(1).mean()))
    return c, (s, R, t), np.array(hist)


def lambda_sweep(mean, U, lam, lm, faces_c, noise_px, s, R, t, regs):
    """对一组测试身份扫 λ：返回平均的关键点残差（px）、稠密三维误差（mm）和系数的马氏范数。"""
    lm_err, dense_err, maha = [], [], []
    for reg in regs:
        e1, e2, e3 = [], [], []
        for d_true, eps in faces_c:                    # d_true：真值形状减均值（不限于前 k 个主成分）
            S_true = mean + d_true
            q = weak_perspective(S_true.reshape(-1, 3)[lm], s, R, t) + noise_px * eps
            c = fit_shape_ridge(q, mean, U, lam, lm, s, R, t, reg)
            S_fit = mean + U @ c
            X = S_fit.reshape(-1, 3)[lm]
            e1.append(np.sqrt(((weak_perspective(X, s, R, t) - q) ** 2).sum(1).mean()))
            e2.append(10 * np.sqrt(((S_fit - S_true).reshape(-1, 3) ** 2).sum(1).mean()))
            e3.append(np.sqrt(np.mean(c ** 2 / lam)))
        lm_err.append(np.mean(e1)); dense_err.append(np.mean(e2)); maha.append(np.mean(e3))
    return np.array(lm_err), np.array(dense_err), np.array(maha)


def check_toy_example():
    """正文 4.5 节的手算例子：2 个系数、2 个关键点。"""
    A = np.array([[1, 0], [0, 1], [-1, 0], [0, 1]], float)
    r = np.array([0.9, 0.3, -1.1, 0.5])
    Lam = np.diag([4.0, 0.25])
    c_ls = np.linalg.solve(A.T @ A, A.T @ r)
    c_map = np.linalg.solve(A.T @ A + 0.5 * np.linalg.inv(Lam), A.T @ r)
    assert np.allclose(c_ls, [1.0, 0.4]) and np.allclose(c_map, [2.0 / 2.125, 0.2])
    res_ls, res_map = ((r - A @ c_ls) ** 2).sum(), ((r - A @ c_map) ** 2).sum()
    assert np.isclose(res_ls, 0.04) and res_map > res_ls
    print(f"[2] toy ridge: c_LS={c_ls}, c_MAP={np.round(c_map, 3)}, residual {res_ls:.3f} -> {res_map:.3f}")


# ============================================================ Part 4: jaw rotation vs blendshape
def jaw_compare(r=np.array([8.0, -6.0]), phi_deg=15.0, n=11):
    """下巴顶点相对下颌关节的位置 r=(z 向前, y 向上)，单位 cm。张嘴 = 绕关节顺时针转 φ。"""
    alphas = np.linspace(0, 1, n)
    rot = lambda a: np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])  # 顺时针
    phi = np.deg2rad(phi_deg)
    arc = np.array([rot(a * phi) @ r for a in alphas])         # 关节旋转（LBS 权重 1）
    delta = rot(phi) @ r - r                                   # blendshape：存一个位移
    chord = r[None] + alphas[:, None] * delta                  # 线性插值
    return alphas, arc, chord, delta


def check_jaw():
    alphas, arc, chord, delta = jaw_compare()
    d_arc, d_chord = np.linalg.norm(arc, axis=1), np.linalg.norm(chord, axis=1)
    assert np.allclose(d_arc, 10.0)                            # 旋转保持到关节的距离
    assert np.allclose(arc[-1], chord[-1]) and np.allclose(arc[0], chord[0])   # 两端相同
    mid = len(alphas) // 2
    shrink = 10.0 - d_chord[mid]
    assert np.isclose(shrink, 10.0 * (1 - np.cos(np.deg2rad(7.5))))   # 弦中点内缩 r(1 - cos(φ/2))
    assert np.allclose(arc[-1], [6.1745, -7.8661], atol=1e-4)
    # 想要 30° 却把 15° 的 blendshape 外推到 α=2：下巴离关节 10.66 cm，向外跑了 6.6 mm
    assert np.isclose(np.linalg.norm(np.array([8.0, -6.0]) + 2 * delta), 10.6597, atol=1e-3)
    # 一个顶点的 LBS 权重为 0.5（一半跟头、一半跟下颌）时，结果就是弦的中点
    R15 = np.array([[np.cos(np.deg2rad(15)), np.sin(np.deg2rad(15))],
                    [-np.sin(np.deg2rad(15)), np.cos(np.deg2rad(15))]])
    lbs_half = 0.5 * np.eye(2) @ np.array([8.0, -6.0]) + 0.5 * R15 @ np.array([8.0, -6.0])
    assert np.allclose(lbs_half, chord[mid])
    _, _, chord30, _ = jaw_compare(phi_deg=30.0)
    shrink30 = 10.0 - np.linalg.norm(chord30[mid])
    print(f"[4] jaw 15 deg: end {np.round(arc[-1], 4)} cm, |delta|={np.linalg.norm(delta):.4f} cm,"
          f" chord midpoint shrink {10 * shrink:.2f} mm (30 deg: {10 * shrink30:.2f} mm)")


# ============================================================ figures
def make_figures(pts, u, v, lm, lam_all, U, mean, regs, curves, noise_px):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
    os.makedirs(OUT_DIR, exist_ok=True)

    # --- figure 1: toy 3DMM
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    sc = ax[0].scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], s=6, cmap="viridis")
    ax[0].scatter(pts[lm, 0], pts[lm, 1], s=28, c="#b5651d", marker="x", label="15 landmarks")
    ax[0].set_aspect("equal"); ax[0].set_title("Synthetic mean face (front view)")
    ax[0].set_xlabel("x (cm)"); ax[0].set_ylabel("y (cm)")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, frameon=False)
    fig.colorbar(sc, ax=ax[0], fraction=0.046, pad=0.03, label="depth z (cm)")
    ratio = lam_all / lam_all.sum()
    kk = np.arange(1, 31)
    ax[1].bar(kk, ratio[:30], color="#2f5d8a")
    ax1b = ax[1].twinx()
    ax1b.plot(kk, np.cumsum(ratio)[:30], "-o", ms=3, color="#b5651d")
    ax1b.set_ylim(0, 1.05); ax1b.set_ylabel("cumulative", color="#b5651d")
    ax[1].set_yscale("log"); ax[1].set_xlabel("component index")
    ax[1].set_ylabel("explained variance ratio")
    ax[1].set_title("PCA spectrum: 10 factors + noise floor")
    mode = U[:, 0].reshape(-1, 3) * np.sqrt(lam_all[0]) * 3
    sc2 = ax[2].scatter(pts[:, 0], pts[:, 1], c=np.linalg.norm(mode, axis=1), s=6, cmap="magma")
    ax[2].set_aspect("equal"); ax[2].set_title("Mode 1: |3 sigma displacement|")
    ax[2].set_xlabel("x (cm)")
    fig.colorbar(sc2, ax=ax[2], fraction=0.046, pad=0.03, label="cm")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/toy_3dmm_pca.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- figure 2: lambda sweep
    lm_err, dense_err, maha = curves
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].semilogx(regs, lm_err, "-o", ms=3, color="#2f5d8a", label="2D landmark RMSE (px)")
    ax[0].semilogx(regs, dense_err, "-s", ms=3, color="#b5651d", label="dense 3D RMSE (mm)")
    ax[0].axvline(noise_px ** 2, ls="--", color="#667085")
    ax[0].text(noise_px ** 2 * 1.3, ax[0].get_ylim()[1] * 0.92, r"$\lambda=\sigma_n^2$", color="#667085", fontsize=9)
    ax[0].set_xlabel(r"regularisation weight $\lambda$"); ax[0].set_ylabel("error")
    ax[0].set_title("Fit vs plausibility (30 coeffs, 15 landmarks)")
    ax[0].legend(frameon=False, fontsize=8, loc="center left")
    ax[1].semilogx(regs, maha, "-o", ms=3, color="#3f7a4f")
    ax[1].axhline(1.0, ls="--", color="#667085")
    ax[1].text(30, 1.25, r"prior: $E[c_i^2/\lambda_i]=1$", color="#667085", fontsize=9)
    ax[1].set_yscale("log"); ax[1].set_xlabel(r"regularisation weight $\lambda$")
    ax[1].set_ylabel(r"RMS of $c_i/\sqrt{\lambda_i}$")
    ax[1].set_title("Coefficient size in prior units")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/landmark_fit_lambda.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- figure 3: jaw arc vs chord
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for phi, col in [(15, "#2f5d8a"), (30, "#b5651d")]:
        a, arc, chord, _ = jaw_compare(phi_deg=phi, n=31)
        ax[0].plot(arc[:, 0], arc[:, 1], "-", color=col, label=f"rotation {phi} deg (arc)")
        ax[0].plot(chord[:, 0], chord[:, 1], "--", color=col, label=f"blendshape {phi} deg (chord)")
        ax[1].plot(a, 10 * (np.linalg.norm(chord, axis=1) - 10), "--", color=col, label=f"blendshape, {phi} deg")
        mid = len(a) // 2
        ax[0].plot([chord[mid, 0], arc[mid, 0]], [chord[mid, 1], arc[mid, 1]], "-", color=col, lw=2.2, alpha=0.5)
    ax[0].plot([8, 5.6], [-6, -4.2], ":", color="#667085")
    ax[0].text(5.45, -4.35, "to jaw joint\n(10 cm)", fontsize=8, color="#667085", ha="right", va="center")
    ax[0].plot(8, -6, "o", color="#202124"); ax[0].text(8.2, -6.05, "chin (closed)", fontsize=8, va="top")
    ax[0].set_xlim(3.4, 9.8); ax[0].set_ylim(-10.0, -3.8)
    ax[0].set_aspect("equal"); ax[0].set_xlabel("z, forward (cm)"); ax[0].set_ylabel("y, up (cm)")
    ax[0].set_title("Chin trajectory while the mouth opens (zoomed)")
    ax[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    ax[1].axhline(0, color="#3f7a4f", label="joint rotation (LBS weight 1)")
    ax[1].set_xlabel("opening amount alpha"); ax[1].set_ylabel("change of distance to joint (mm)")
    ax[1].set_title("Chord shortcut: chin moves toward the joint")
    ax[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/jaw_arc_vs_chord.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    check_alignment()
    check_toy_example()

    # ---- Part 2: toy 3DMM
    pts, u, v = base_face()
    lm = landmark_ids(u, v)
    fields, sigma = identity_factors(pts, u, v)
    S_train = sample_identities(200, pts, fields, sigma)
    K = 30
    mean, U, lam, lam_all = build_pca(S_train, K)
    ratio = lam_all / lam_all.sum()
    assert np.allclose(U.T @ U, np.eye(K), atol=1e-8)                 # 基正交
    assert np.sum(lam_all > 1e-12) <= 199                             # m 个样本最多 m-1 个主成分
    assert np.cumsum(ratio)[9] > 0.95 and ratio[10] < 0.01            # 10 个因子之后是噪声平台
    C_train = (S_train - mean) @ U                                    # 训练样本在基上的系数
    assert np.allclose(C_train.var(0), lam, rtol=1e-6)                # 系数方差 = 特征值
    corr = np.corrcoef(C_train[:, :5].T)
    assert np.abs(corr - np.eye(5)).max() < 1e-6                      # 系数两两不相关
    print(f"[3] toy 3DMM: n={len(pts)} vertices, 3n={3 * len(pts)}, top-10 explain "
          f"{np.cumsum(ratio)[9]:.4f}, ratio[10]={ratio[10]:.2e}; Var(c_i) == lambda_i")

    # ---- Part 3: fitting
    S_test = sample_identities(40, pts, fields, sigma)
    s0, R0, t0, noise_px = 10.0, euler_R(20, -5), np.array([256.0, 256.0]), 1.5
    faces = [(S_test[i] - mean, rng.normal(0, 1, (len(lm), 2))) for i in range(len(S_test))]
    regs = np.logspace(-3, 4, 22)
    curves = lambda_sweep(mean, U, lam, lm, faces, noise_px, s0, R0, t0, regs)
    lm_err, dense_err, maha = curves
    i_best = int(np.argmin(dense_err))
    assert np.all(np.diff(lm_err) > -1e-9)                            # λ 增大，关键点残差单调不减
    assert dense_err[0] > 1.5 * dense_err[i_best] and dense_err[-1] > 1.5 * dense_err[i_best]   # U 形
    assert 0.1 * noise_px ** 2 < regs[i_best] < 10 * noise_px ** 2    # 最优 λ 在 σ_n² 附近
    print(f"[3] lambda sweep: lambda=1e-3 dense {dense_err[0]:.2f} mm / lm {lm_err[0]:.2f} px; "
          f"best lambda={regs[i_best]:.2f} dense {dense_err[i_best]:.2f} mm / lm {lm_err[i_best]:.2f} px; "
          f"lambda=1e4 dense {dense_err[-1]:.2f} mm")

    S_true = S_test[0]
    q = weak_perspective(S_true.reshape(-1, 3)[lm], s0, R0, t0) + noise_px * faces[0][1]
    c_alt, (s1, R1, t1), hist = fit_alternating(q, mean, U, lam, lm, reg=noise_px ** 2)
    ang = np.degrees(np.arccos(np.clip((np.trace(R1.T @ R0) - 1) / 2, -1, 1)))
    size = lambda S: np.sqrt(((S.reshape(-1, 3)[:, :2] - S.reshape(-1, 3)[:, :2].mean(0)) ** 2).sum(1).mean())
    img_size_ratio = s1 * size(mean + U @ c_alt) / (s0 * size(S_true))   # 图像里的脸大小
    assert hist[-1] < hist[0] and ang < 15 and abs(img_size_ratio - 1) < 0.03
    print(f"[3] alternating fit: landmark RMSE {hist[0]:.2f} -> {hist[-1]:.2f} px, "
          f"scale {s1:.2f} (true {s0}), rotation error {ang:.1f} deg, image-space size ratio {img_size_ratio:.3f}")

    check_jaw()
    make_figures(pts, u, v, lm, lam_all, U, mean, regs, curves, noise_px)
    print("all checks passed; figures in", OUT_DIR)
