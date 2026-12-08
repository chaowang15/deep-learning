"""Numerical checks and figures for the math-foundation post.

Run:  python code/foundations/math_checks.py
Every formula on the page that can be checked numerically is checked here.
Figures go to assets/math-foundation/.
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
torch.manual_seed(0)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "assets", "math-foundation")
# FIG_LANG=en writes English versions of the figures that have Chinese labels, as <name>-en.png.
FIG_EN = os.environ.get("FIG_LANG") == "en"


def tr(zh, en):
    return en if FIG_EN else zh


def figpath(name):
    return os.path.join(FIG, name.replace(".png", "-en.png") if FIG_EN else name)

os.makedirs(FIG, exist_ok=True)


def close(a, b, tol, name):
    a, b = float(torch.as_tensor(a).detach()), float(torch.as_tensor(b).detach())
    ok = abs(a - b) <= tol
    print(f"{'OK ' if ok else 'BAD'} {name}: {a:.4f} vs {b:.4f}")
    assert ok, name


# ---------- 2. expectation / variance ----------
N = 2_000_000
x = torch.randn(N)
y = 0.5 * x + 0.8 * torch.randn(N)               # correlated with x
close((x + y).var(), x.var() + y.var() + 2 * torch.cov(torch.stack([x, y]))[0, 1], 1e-2, "Var(X+Y)=VarX+VarY+2Cov")
close((3 * x + 5).var(), 9 * x.var(), 2e-2, "Var(aX+b)=a^2 VarX")

# conditional expectation is the MSE-optimal predictor: x0 in {-1,+1}, xt = x0 + 0.5 eps
x0 = torch.randint(0, 2, (N,)).float() * 2 - 1
xt = x0 + 0.5 * torch.randn(N)
cond_mean = torch.tanh(xt / 0.25)                # E[x0|xt] = tanh(xt / s^2) for s=0.5
mse_opt = ((x0 - cond_mean) ** 2).mean()
mse_id = ((x0 - xt.clamp(-1, 1)) ** 2).mean()
print(f"OK  MSE of E[x0|xt]={mse_opt:.4f} < MSE of clamp(xt)={mse_id:.4f}")
assert mse_opt < mse_id

# Monte Carlo: E[x^2] for x~N(0,1) equals 1, error ~ 1/sqrt(n)
for n in [100, 10_000, 1_000_000]:
    est = (torch.randn(n) ** 2).mean()
    print(f"    MC n={n:>8}: E[x^2] ~ {est:.4f}")

# importance sampling: E_p[f] = E_q[(p/q) f]; a too-narrow q (s^2 <= 1/2) has infinite variance
P = torch.distributions.Normal(0., 1.)
for name, Q, fn, true in [("P(x>3), q=N(3,1)", torch.distributions.Normal(3., 1.), lambda v: (v > 3).float(),
                           1 - P.cdf(torch.tensor(3.))),
                          ("E[x^2], q=N(0,2^2)", torch.distributions.Normal(0., 2.), lambda v: v ** 2, 1.0)]:
    v = Q.sample((N,))
    w = (P.log_prob(v) - Q.log_prob(v)).exp()
    close((w * fn(v)).mean(), true, 2e-3 if true < 0.01 else 1e-2, f"importance sampling {name}")
v = torch.distributions.Normal(0., 2.).sample((N,))
wt = (-v ** 2 / 2).exp() / torch.distributions.Normal(0., 2.).log_prob(v).exp()   # unnormalized p~
close((wt * v ** 2).sum() / wt.sum(), 1.0, 1e-2, "self-normalized importance sampling E[x^2]")

# ---------- 3. Gaussian ----------
close(torch.distributions.Normal(0., 1.).log_prob(torch.tensor(0.)).exp(), 1 / math.sqrt(2 * math.pi), 1e-6, "N(0,1) pdf at 0")
# pdf can exceed 1
print(f"    N(0, 0.1^2) pdf at 0 = {torch.distributions.Normal(0., 0.1).log_prob(torch.tensor(0.)).exp():.3f} (>1 is fine)")
# linear transform: x = mu + L z with L L^T = Sigma
Sigma = torch.tensor([[2.0, 0.6], [0.6, 1.0]])
mu = torch.tensor([1.0, -2.0])
L = torch.linalg.cholesky(Sigma)
z = torch.randn(N, 2)
xs = mu + z @ L.T
close((xs.mean(0) - mu).abs().max(), 0, 1e-2, "E[mu + L z] = mu")
close((torch.cov(xs.T) - Sigma).abs().max(), 0, 1e-2, "Cov(mu + L z) = Sigma")
# sum of independent Gaussians
a, b = 0.6, 0.8
close((a * torch.randn(N) + b * torch.randn(N)).var(), a * a + b * b, 1e-2, "a e1 + b e2 ~ N(0,a^2+b^2)")
# norm concentration in high dim
for d in [2, 64, 4096]:
    r = torch.randn(10_000, d).norm(dim=1)
    print(f"    d={d:>5}: ||eps|| mean {r.mean():.2f}, std {r.std():.2f}, sqrt(d)={math.sqrt(d):.2f}")
# product of Gaussians (completing the square): prior N(m0,v0) * likelihood N(y; x, v1) -> posterior
m0, v0, yobs, v1 = 0.0, 1.0, 2.0, 0.5
v_post = 1 / (1 / v0 + 1 / v1)
m_post = v_post * (m0 / v0 + yobs / v1)
grid = torch.linspace(-6, 8, 200001)
logp = -(grid - m0) ** 2 / (2 * v0) - (yobs - grid) ** 2 / (2 * v1)
w = torch.softmax(logp, 0)
close((w * grid).sum(), m_post, 1e-4, "posterior mean (completing the square)")
close((w * (grid - m_post) ** 2).sum(), v_post, 1e-4, "posterior var")

# conditional of a joint Gaussian: mean = mu_x + S_xy S_yy^-1 (y - mu_y), cov = Schur complement
Sigma3 = torch.tensor([[2.0, 0.8, -0.5], [0.8, 1.0, 0.3], [-0.5, 0.3, 1.5]])
mu3 = torch.tensor([1.0, -1.0, 0.5])
z3 = mu3 + torch.randn(N, 3) @ torch.linalg.cholesky(Sigma3).T
Sxy, Syy = Sigma3[:1, 1:], Sigma3[1:, 1:]
Areg = Sxy @ torch.linalg.inv(Syy)
Y3 = torch.cat([z3[:, 1:] - mu3[1:], torch.ones(N, 1)], 1)
coef = torch.linalg.lstsq(Y3, z3[:, :1]).solution
close((coef[:2, 0] - Areg[0]).abs().max(), 0, 1e-2, "joint Gaussian: regression coef = S_xy S_yy^-1")
close((z3[:, :1] - Y3 @ coef).var(), Sigma3[0, 0] - (Areg @ Sxy.T).item(), 1e-2, "joint Gaussian: residual var = Schur complement")
# flow-matching 1D example: x0~N(2,0.5^2), xt=(1-t)x0+t eps; E[x0|xt], E[eps-x0|xt], Var[x0|xt]
mfm, sfm, tfm = 2.0, 0.5, 0.6
x0f, epsf = mfm + sfm * torch.randn(2 * N), torch.randn(2 * N)
xtf = (1 - tfm) * x0f + tfm * epsf
Vt = (1 - tfm) ** 2 * sfm ** 2 + tfm ** 2
for xv in [0.0, 1.5]:
    near = (xtf - xv).abs() < 0.01
    close(x0f[near].mean(), mfm + (1 - tfm) * sfm ** 2 / Vt * (xv - (1 - tfm) * mfm), 1e-2, f"E[x0|xt={xv}]")
    close((epsf - x0f)[near].mean(), -mfm + (tfm - (1 - tfm) * sfm ** 2) / Vt * (xv - (1 - tfm) * mfm), 2e-2, f"E[eps-x0|xt={xv}]")
    close(x0f[near].var(), sfm ** 2 * tfm ** 2 / Vt, 1e-2, f"Var[x0|xt={xv}]")

# ---------- 4. change of variables ----------
# z~N(0,1), x = exp(z) (log-normal). p_x(x) = p_z(log x) / x
xv = torch.tensor(1.7)
p_formula = torch.distributions.Normal(0., 1.).log_prob(torch.log(xv)).exp() / xv
p_true = torch.distributions.LogNormal(0., 1.).log_prob(xv).exp()
close(p_formula, p_true, 1e-6, "change of variables, log-normal")
# linear map in 2D: det
A = torch.tensor([[2.0, 1.0], [0.0, 3.0]])
xq = torch.tensor([0.3, -0.4])
p_x = torch.distributions.MultivariateNormal(torch.zeros(2), A @ A.T).log_prob(xq).exp()
p_z = torch.distributions.MultivariateNormal(torch.zeros(2), torch.eye(2)).log_prob(torch.linalg.solve(A, xq)).exp() / torch.det(A).abs()
close(p_x, p_z, 1e-6, "change of variables, x = A z")

# ---------- 5. information theory ----------
p = torch.tensor([0.5, 0.25, 0.25])
q = torch.tensor([0.4, 0.4, 0.2])
H = -(p * p.log()).sum()
CE = -(p * q.log()).sum()
KL = (p * (p / q).log()).sum()
close(CE, H + KL, 1e-6, "CE = H + KL")
close(torch.distributions.kl_divergence(torch.distributions.Categorical(p), torch.distributions.Categorical(q)), KL, 1e-6, "KL categorical")
print(f"    KL(p||q)={KL:.4f}, KL(q||p)={(q * (q / p).log()).sum():.4f} (asymmetric)")
# Gaussian KL closed form, 1D and multi-D
m1, s1, m2, s2 = 0.3, 0.7, -0.5, 1.3
kl1 = math.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5
close(kl1, torch.distributions.kl_divergence(torch.distributions.Normal(m1, s1), torch.distributions.Normal(m2, s2)), 1e-6, "KL 1D Gaussian")
S1 = torch.tensor([[1.0, 0.3], [0.3, 0.5]])
S2 = torch.tensor([[2.0, -0.2], [-0.2, 1.0]])
M1, M2 = torch.tensor([0.1, 0.2]), torch.tensor([-0.3, 0.4])
dlt = M2 - M1
klm = 0.5 * (torch.logdet(S2) - torch.logdet(S1) - 2 + torch.trace(torch.linalg.solve(S2, S1)) + dlt @ torch.linalg.solve(S2, dlt))
close(klm, torch.distributions.kl_divergence(torch.distributions.MultivariateNormal(M1, S1), torch.distributions.MultivariateNormal(M2, S2)), 1e-5, "KL multi-D Gaussian")
# VAE KL to N(0,I) with diagonal posterior
mu_z = torch.tensor([0.5, -1.0, 0.2]); logvar = torch.tensor([-0.3, 0.4, 0.0])
kl_vae = 0.5 * (mu_z ** 2 + logvar.exp() - 1 - logvar).sum()
kl_ref = torch.distributions.kl_divergence(torch.distributions.Normal(mu_z, (0.5 * logvar).exp()), torch.distributions.Normal(0., 1.)).sum()
close(kl_vae, kl_ref, 1e-6, "VAE KL term")

# forward vs reverse KL: fit one Gaussian to a bimodal mixture
xs1 = torch.linspace(-8, 8, 4001)
dx = xs1[1] - xs1[0]
mix = 0.5 * torch.distributions.Normal(-2.5, 0.6).log_prob(xs1).exp() + 0.5 * torch.distributions.Normal(2.5, 0.6).log_prob(xs1).exp()


def fit(direction):
    m = torch.tensor(0.8, requires_grad=True)
    ls = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.Adam([m, ls], lr=0.05)
    for _ in range(3000):
        qd = torch.distributions.Normal(m, ls.exp()).log_prob(xs1).exp() + 1e-12
        if direction == "forward":   # KL(p||q)
            loss = (mix * ((mix + 1e-12).log() - qd.log())).sum() * dx
        else:                        # KL(q||p)
            loss = (qd * (qd.log() - (mix + 1e-12).log())).sum() * dx
        opt.zero_grad(); loss.backward(); opt.step()
    return m.item(), ls.exp().item()


mf, sf = fit("forward")
mr, sr = fit("reverse")
print(f"    forward KL fit: mean {mf:.2f}, std {sf:.2f}; reverse KL fit: mean {mr:.2f}, std {sr:.2f}")
fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=150)
ax.fill_between(xs1, mix, color="#cfd8e3", label=tr("p（双峰）", "p (bimodal)"))
ax.plot(xs1, torch.distributions.Normal(mf, sf).log_prob(xs1).exp(), color="#2a6fdb", lw=2, label="argmin KL(p‖q)")
ax.plot(xs1, torch.distributions.Normal(mr, sr).log_prob(xs1).exp(), color="#e0662b", lw=2, ls="--", label="argmin KL(q‖p)")
ax.set_xlim(-6, 6); ax.set_yticks([]); ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(figpath("kl-forward-reverse.png")); plt.close(fig)

# ---------- 6. MLE ----------
data = 3.0 + 2.0 * torch.randn(100_000)
close(data.mean(), 3.0, 2e-2, "Gaussian MLE mean = sample mean")
close(((data - data.mean()) ** 2).mean().sqrt(), 2.0, 2e-2, "Gaussian MLE std")
# BCE = - Bernoulli log-likelihood
logits = torch.randn(10); target = torch.randint(0, 2, (10,)).float()
pp = torch.sigmoid(logits)
bce_manual = -(target * pp.log() + (1 - target) * (1 - pp).log()).mean()
close(bce_manual, torch.nn.functional.binary_cross_entropy_with_logits(logits, target), 1e-6, "BCE = -Bernoulli log-lik")
# average log-lik = -H(p_hat, q) exactly (eq 25a); -> E_p_data[log q] as n grows; KL numbers of the two-pixel example
p_d = torch.tensor([0.4, 0.1, 0.1, 0.4]); q = torch.tensor([0.5, 0.1, 0.1, 0.3]); g = torch.Generator().manual_seed(0)
for n in [10, 1_000, 100_000]:
    x = torch.multinomial(p_d, n, replacement=True, generator=g)
    p_hat = torch.bincount(x, minlength=4) / n
    close(q.log()[x].mean(), (p_hat * q.log()).sum(), 1e-5, f"avg log-lik = sum p_hat log q (n={n})")
close((p_hat * q.log()).sum(), (p_d * q.log()).sum(), 1e-2, "-> E_p_data[log q] (n=1e5)")
H = -(p_d * p_d.log()).sum()
close(H, 1.194, 1e-3, "H(p_data) two-pixel")
close(-torch.log(torch.tensor(0.25)) - H, 0.193, 1e-3, "KL(p_data || uniform) two-pixel")

# ---------- 7. Jensen / ELBO ----------
# toy latent model: z~N(0,1), x|z ~ N(z, 0.5^2) -> p(x)=N(0, 1.25). posterior N(0.8x, 0.2)
xo = torch.tensor(1.0)
logpx = torch.distributions.Normal(0., math.sqrt(1.25)).log_prob(xo)


def elbo(qm, qs, n=400_000):
    zz = qm + qs * torch.randn(n)
    lj = torch.distributions.Normal(0., 1.).log_prob(zz) + torch.distributions.Normal(zz, 0.5).log_prob(xo)
    return (lj - torch.distributions.Normal(qm, qs).log_prob(zz)).mean()


e_bad = elbo(0.0, 1.0)
e_opt = elbo(0.8, math.sqrt(0.2))
gap = torch.distributions.kl_divergence(torch.distributions.Normal(0., 1.), torch.distributions.Normal(0.8, math.sqrt(0.2)))
print(f"    log p(x)={logpx:.4f}; ELBO(q=N(0,1))={e_bad:.4f}; ELBO(q=posterior)={e_opt:.4f}")
close(logpx - e_bad, gap, 1e-2, "gap = KL(q || p(z|x))")
close(e_opt, logpx, 1e-3, "ELBO tight at true posterior")

# ---------- 8. score, Langevin, Tweedie ----------
m_, s_ = 1.5, 0.7
xv = torch.tensor(0.4, requires_grad=True)
torch.distributions.Normal(m_, s_).log_prob(xv).backward()
close(xv.grad, -(0.4 - m_) / s_ ** 2, 1e-6, "Gaussian score = -(x-mu)/sigma^2")

# 2D mixture: score via autograd, Langevin sampling
means = torch.tensor([[-2.0, 0.0], [2.0, 1.0]])


def log_p(x):
    comp = torch.distributions.MultivariateNormal(means, 0.3 * torch.eye(2))
    return torch.logsumexp(comp.log_prob(x[:, None, :]), dim=1) + math.log(0.5)


def score(x):
    x = x.detach().requires_grad_(True)
    return torch.autograd.grad(log_p(x).sum(), x)[0]


xl = torch.randn(2000, 2) * 3
step = 0.01
for _ in range(1000):
    xl = xl + step * score(xl) + math.sqrt(2 * step) * torch.randn_like(xl)
frac = (xl[:, 0] > 0).float().mean()
print(f"    Langevin: fraction in right mode {frac:.3f} (target 0.5); right-mode mean {xl[xl[:,0]>0].mean(0).tolist()}")

fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
g = torch.stack(torch.meshgrid(torch.linspace(-4, 4, 21), torch.linspace(-2.5, 3.5, 16), indexing="xy"), -1).reshape(-1, 2)
sc = score(g)
sc = sc / (sc.norm(dim=1, keepdim=True) + 1e-8)
ax.quiver(g[:, 0], g[:, 1], sc[:, 0], sc[:, 1], color="#98a2b3", width=0.003, scale=30)
ax.scatter(xl[:, 0], xl[:, 1], s=2, color="#e0662b", alpha=0.5)
ax.set_xlim(-4.3, 4.3); ax.set_ylim(-2.8, 3.8); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); fig.savefig(os.path.join(FIG, "score-langevin.png")); plt.close(fig)

# Tweedie: x0 ~ two points, xt = a x0 + s eps. E[x0|xt] = (xt + s^2 score_t(xt)) / a
a_t, s_t = 0.8, 0.6
xt_q = torch.tensor([0.3, -1.1, 2.0])


def log_pt(x):
    pts = torch.tensor([-1.0, 1.0])
    return torch.logsumexp(torch.distributions.Normal(a_t * pts, s_t).log_prob(x[:, None]), 1)


xq_ = xt_q.clone().requires_grad_(True)
sc_t = torch.autograd.grad(log_pt(xq_).sum(), xq_)[0]
tweedie = (xt_q + s_t ** 2 * sc_t) / a_t
exact = torch.tanh(a_t * xt_q / s_t ** 2)       # posterior mean for x0 in {-1,1}
close((tweedie - exact).abs().max(), 0, 1e-5, "Tweedie formula")
# eps-prediction <-> score: E[eps|xt] = -s_t * score
eps_hat = (xt_q - a_t * exact) / s_t
close((eps_hat + s_t * sc_t).abs().max(), 0, 1e-5, "E[eps|xt] = -s_t * score")

# ---------- 9. ODE: Euler vs Heun on dx/dt = -x ----------
def solve(n, method):
    h = 1.0 / n; xv_ = 1.0
    for _ in range(n):
        f = -xv_
        if method == "euler":
            xv_ = xv_ + h * f
        else:
            xp = xv_ + h * f
            xv_ = xv_ + h * 0.5 * (f - xp)
    return xv_


exact1 = math.exp(-1)
rows = []
for n in [2, 4, 8, 16, 32]:
    rows.append((n, abs(solve(n, "euler") - exact1), abs(solve(n, "heun") - exact1)))
    print(f"    n={n:>2}: Euler err {rows[-1][1]:.2e}, Heun err {rows[-1][2]:.2e}")
fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=150)
ax.loglog([r[0] for r in rows], [r[1] for r in rows], "o-", color="#2a6fdb", label=tr("Euler（1 阶）", "Euler (1st order)"))
ax.loglog([r[0] for r in rows], [r[2] for r in rows], "s-", color="#e0662b", label=tr("Heun（2 阶）", "Heun (2nd order)"))
ax.set_xlabel("steps"); ax.set_ylabel("|error| at t=1"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(figpath("euler-heun.png")); plt.close(fig)

# ---------- 10. linear algebra ----------
A = torch.randn(3, 4); B = torch.randn(4, 3); C = torch.randn(3, 3)
close(torch.trace(A @ B), torch.trace(B @ A), 1e-4, "tr(AB) = tr(BA)")
D = torch.randn(3, 3); E = torch.randn(3, 3)
close(torch.trace(C @ D @ E), torch.trace(E @ C @ D), 1e-4, "tr(CDE) = tr(ECD)")
print(f"    tr(CDE)={torch.trace(C @ D @ E):.3f} vs tr(CED)={torch.trace(C @ E @ D):.3f} (not equal in general)")
va = torch.randn(3)
close(torch.trace(C @ va[:, None] @ va[None, :]), va @ C @ va, 1e-4, "tr(C a a^T) = a^T C a")
close(torch.trace(C), torch.linalg.eigvals(C).real.sum(), 1e-4, "tr = sum of eigenvalues")
close(torch.det(C), torch.linalg.eigvals(C).prod().real, 1e-4, "det = prod of eigenvalues")
# E[(x-m)^T A (x-m)] = tr(A Sigma); E[x^T A x] = tr(A Sigma) + mu^T A mu
Am = torch.tensor([[1.0, 0.5], [0.5, 2.0]])
q1 = (((xs - mu) @ Am) * (xs - mu)).sum(1).mean()
close(q1, torch.trace(Am @ Sigma), 2e-2, "E[(x-mu)^T A (x-mu)] = tr(A Sigma)")
q2 = ((xs @ Am) * xs).sum(1).mean()
close(q2, torch.trace(Am @ Sigma) + mu @ Am @ mu, 5e-2, "E[x^T A x] = tr(A Sigma) + mu^T A mu")
# low rank via SVD (Eckart-Young)
W = torch.randn(64, 8) @ torch.randn(8, 64) + 0.01 * torch.randn(64, 64)
U, S, Vh = torch.linalg.svd(W)
for r in [1, 4, 8, 16]:
    Wr = U[:, :r] @ torch.diag(S[:r]) @ Vh[:r]
    print(f"    rank {r:>2}: relative error {(W - Wr).norm() / W.norm():.4f}")
# cosine similarity
u, v = torch.randn(512), torch.randn(512)
close(torch.nn.functional.cosine_similarity(u, v, dim=0), (u / u.norm()) @ (v / v.norm()), 1e-6, "cosine = dot of unit vectors")
print("all math checks passed")
