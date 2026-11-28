"""2-D experiments for the score-sde post (CPU, ~4 min). All scores of the Gaussian-mixture data are known in closed form,
so every learned quantity can be checked against the truth.

Convention (same as the DDPM / DDIM / flow-matching posts): t=0 data, t=1 noise, x_t = alpha_t x0 + sigma_t eps.
The network predicts eps; the score is s = -eps_hat / sigma_t.

E1  Langevin vs annealed Langevin with the exact score (two Gaussians, weights 0.2 / 0.8)  -> mode weights
E2  single-noise denoising score matching: learned vs true score, error vs density
E3  VP / VE SDE: train, then reverse SDE (Euler-Maruyama), probability-flow ODE (Euler, Heun), predictor-corrector
E4  exact log-likelihood through the probability-flow ODE (learned score vs true score vs true density)
"""
import json, math, time
from pathlib import Path
import torch, torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(4)
OUT = Path(__file__).resolve().parents[2] / "assets" / "score-sde"
OUT.mkdir(parents=True, exist_ok=True)
RES = {}


# ---------------------------------------------------------------- Gaussian mixtures with closed-form scores
class GMM:
    def __init__(self, w, mu, cov):
        self.w, self.mu, self.cov = torch.tensor(w), torch.tensor(mu), torch.tensor(cov)

    def sample(self, n):
        k = torch.multinomial(self.w, n, replacement=True)
        L = torch.linalg.cholesky(self.cov)                            # [K, 2, 2]
        return self.mu[k] + (L[k] @ torch.randn(n, 2, 1)).squeeze(-1), k

    def perturbed(self, a, s):
        """Law of x_t = a x0 + s eps is again a GMM: means a mu, covariances a^2 Sigma + s^2 I."""
        return GMM.__new__(GMM)._set(self.w, a * self.mu, a * a * self.cov + s * s * torch.eye(2))

    def _set(self, w, mu, cov):
        self.w, self.mu, self.cov = w, mu, cov
        return self

    def logp_score(self, x):
        """x [N, 2] -> log p(x) [N], grad log p(x) [N, 2]."""
        P = torch.linalg.inv(self.cov)                                 # precisions [K, 2, 2]
        d = x[:, None, :] - self.mu[None]                              # [N, K, 2]
        Pd = torch.einsum("kij,nkj->nki", P, d)
        logn = -0.5 * (d * Pd).sum(-1) - 0.5 * torch.logdet(self.cov)[None] - math.log(2 * math.pi)
        lw = logn + self.w.log()[None]                                 # [N, K]
        logp = torch.logsumexp(lw, 1)
        r = (lw - logp[:, None]).exp()                                 # responsibilities
        return logp, -(r[:, :, None] * Pd).sum(1)


TWO = GMM([0.2, 0.8], [[-5., -5.], [5., 5.]], [torch.eye(2).tolist()] * 2)
ang = torch.tensor([0, 1, 2, 3, 4, 5]) * (2 * math.pi / 6)
def rot(th, a, b):
    R = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return (R @ torch.diag(torch.tensor([a, b])) @ R.T).tolist()
DATA = GMM([0.30, 0.22, 0.16, 0.13, 0.11, 0.08],
           (3.0 * torch.stack([ang.cos(), ang.sin()], 1)).tolist(),
           [rot(float(t) + math.pi / 2, 0.55 ** 2, 0.15 ** 2) for t in ang])   # elongated along the ring


def sliced_w2(a, b, n_proj=256):
    """Sliced Wasserstein-2 distance between two equal-size point clouds."""
    th = torch.rand(n_proj) * math.pi
    d = torch.stack([th.cos(), th.sin()], 1)
    pa, pb = (a @ d.T).sort(0)[0], (b @ d.T).sort(0)[0]
    return float(((pa - pb) ** 2).mean().sqrt())


def mode_weights(x, gmm):
    d = ((x[:, None] - gmm.mu[None]) ** 2).sum(-1)
    return torch.bincount(d.argmin(1), minlength=len(gmm.w)).float() / len(x)


# ---------------------------------------------------------------- E1: Langevin with the exact score
def e1():
    n = 5000
    x0 = torch.rand(n, 2) * 16 - 8                                     # uniform init on [-8, 8]^2
    x = x0.clone()
    delta = 0.1
    for _ in range(1000):                                              # x <- x + delta * score + sqrt(2 delta) z
        x = x + delta * TWO.logp_score(x)[1] + math.sqrt(2 * delta) * torch.randn_like(x)
    plain = x
    sig = torch.logspace(math.log10(10), math.log10(0.1), 10)          # sigma_1 > ... > sigma_L
    x = x0.clone()
    for s in sig:
        pt = TWO.perturbed(1.0, float(s))                              # p_sigma = p * N(0, sigma^2 I)
        step = 0.1 * float(s) ** 2                                     # alpha_i proportional to sigma_i^2
        for _ in range(100):
            x = x + step * pt.logp_score(x)[1] + math.sqrt(2 * step) * torch.randn_like(x)
    annealed = x
    RES["e1"] = {"true_w_upper": 0.8,
                 "langevin_w_upper": float((plain.sum(1) > 0).float().mean()),
                 "annealed_w_upper": float((annealed.sum(1) > 0).float().mean())}
    torch.save({"plain": plain, "annealed": annealed, "true": TWO.sample(n)[0]}, "/tmp/score_e1.pt")
    print("E1", RES["e1"], flush=True)


# ---------------------------------------------------------------- networks
class EpsMLP(nn.Module):
    """eps_theta(x_t, t): [B, 2], [B] -> [B, 2]. Input is scaled by 1/sqrt(alpha^2 v + sigma^2) (v: data variance)."""
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 + 32, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        self.register_buffer("freq", 2.0 ** torch.arange(16).float() * 0.5)

    def forward(self, x, t, c_in):
        tf = t[:, None] * self.freq[None]
        return self.net(torch.cat([x * c_in[:, None], tf.sin(), tf.cos()], 1))


def train(model, sample_t, coef, data, steps=8000, bs=1024, lr=2e-3, var=9.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for i in range(steps):
        x0 = data.sample(bs)[0]
        t = sample_t(bs)
        a, s = coef(t)
        eps = torch.randn_like(x0)
        x_t = a[:, None] * x0 + s[:, None] * eps                        # x_t = alpha_t x0 + sigma_t eps
        loss = ((model(x_t, t, (a * a * var + s * s).rsqrt()) - eps) ** 2).mean()   # = sigma_t^2-weighted DSM
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return loss.item()


# ---------------------------------------------------------------- E2: single-noise DSM
def e2():
    sigma = 0.3
    m = EpsMLP()
    train(m, lambda b: torch.zeros(b), lambda t: (torch.ones_like(t), torch.full_like(t, sigma)), TWO, steps=4000, var=26.0)
    u = torch.linspace(-8, 8, 161)
    line = torch.stack([u, u], 1)                                      # diagonal from (-8,-8) to (8,8)
    pt = TWO.perturbed(1.0, sigma)
    logp, s_true = pt.logp_score(line)
    with torch.no_grad():
        s_hat = -m(line, torch.zeros(161), torch.full((161,), (26 + sigma ** 2) ** -0.5)) / sigma
    err = (s_hat - s_true).norm(dim=1)
    g = torch.linspace(-8, 8, 17)
    gx, gy = torch.meshgrid(g, g, indexing="xy")
    grid = torch.stack([gx.flatten(), gy.flatten()], 1)
    with torch.no_grad():
        sg_hat = -m(grid, torch.zeros(len(grid)), torch.full((len(grid),), (26 + sigma ** 2) ** -0.5)) / sigma
    torch.save({"u": u, "logp": logp, "err": err, "s_true_norm": s_true.norm(dim=1), "grid": grid,
                "sg_hat": sg_hat, "sg_true": pt.logp_score(grid)[1], "sigma": sigma}, "/tmp/score_e2.pt")
    near = logp > logp.max() - 4
    RES["e2"] = {"sigma": sigma, "err_high_density": float(err[near].mean()),
                 "err_low_density_center": float(err[70:91].mean()),        # |u| <= 1: between the two modes
                 "true_norm_center": float(s_true.norm(dim=1)[70:91].mean())}
    print("E2", RES["e2"], flush=True)


# ---------------------------------------------------------------- SDEs
class VP:
    """dx = -1/2 beta(t) x dt + sqrt(beta(t)) dw, beta(t) = b0 + t (b1 - b0)  (DDPM in continuous time)."""
    name, b0, b1, t_eps = "VP", 0.1, 20.0, 1e-3
    def beta(self, t): return self.b0 + t * (self.b1 - self.b0)
    def coef(self, t):
        a = torch.exp(-0.5 * (self.b0 * t + 0.5 * (self.b1 - self.b0) * t * t))
        return a, (1 - a * a).sqrt()
    def f_g2(self, x, t): return -0.5 * self.beta(t)[:, None] * x, self.beta(t)
    def prior(self, n): return torch.randn(n, 2)
    def prior_logp(self, x): return -0.5 * (x * x).sum(1) - math.log(2 * math.pi)


class VE:
    """dx = sqrt(d sigma^2/dt) dw, sigma(t) = smin (smax/smin)^t  (NCSN / SMLD in continuous time)."""
    name, smin, smax, t_eps = "VE", 0.01, 12.0, 1e-3
    def coef(self, t):
        return torch.ones_like(t), self.smin * (self.smax / self.smin) ** t
    def f_g2(self, x, t):
        s = self.coef(t)[1]
        return torch.zeros_like(x), 2 * s * s * math.log(self.smax / self.smin)
    def prior(self, n): return self.smax * torch.randn(n, 2)
    def prior_logp(self, x): return -0.5 * (x * x).sum(1) / self.smax ** 2 - math.log(2 * math.pi * self.smax ** 2)


def score_fn(model, sde, var=9.0):
    def s(x, t):
        a, sg = sde.coef(t)
        return -model(x, t, (a * a * var + sg * sg).rsqrt()) / sg[:, None]     # s = -eps_hat / sigma_t
    return s


def true_score_fn(sde):
    def s(x, t):
        a, sg = sde.coef(t[:1])
        return DATA.perturbed(float(a), float(sg)).logp_score(x)[1]
    return s


@torch.no_grad()
def sample(sde, score, n, steps, method, snr=0.16, return_path=False):
    """Integrate from t=1 to t=t_eps. h > 0 is the step size; time goes backwards."""
    x = sde.prior(n)
    ts = torch.linspace(1.0, sde.t_eps, steps + 1)
    path = [x]
    for i in range(steps):
        t, h = ts[i].expand(n), float(ts[i] - ts[i + 1])
        f, g2 = sde.f_g2(x, t)
        g2 = g2 if torch.is_tensor(g2) else torch.full((n,), g2)
        if method == "sde":                                             # reverse SDE, Euler-Maruyama
            x = x - (f - g2[:, None] * score(x, t)) * h + (g2 * h).sqrt()[:, None] * torch.randn_like(x)
        elif method == "ode":                                           # probability-flow ODE, Euler
            x = x - (f - 0.5 * g2[:, None] * score(x, t)) * h
        elif method == "heun":                                          # probability-flow ODE, Heun (2 NFE / step)
            d1 = f - 0.5 * g2[:, None] * score(x, t)
            xe = x - d1 * h
            t2 = ts[i + 1].expand(n)
            f2, g22 = sde.f_g2(xe, t2)
            g22 = g22 if torch.is_tensor(g22) else torch.full((n,), g22)
            d2 = f2 - 0.5 * g22[:, None] * score(xe, t2)
            x = x - 0.5 * (d1 + d2) * h
        elif method == "pc":                                            # predictor (reverse SDE) + 1 Langevin corrector
            x = x - (f - g2[:, None] * score(x, t)) * h + (g2 * h).sqrt()[:, None] * torch.randn_like(x)
            t2 = ts[i + 1].expand(n)
            sc = score(x, t2)
            z = torch.randn_like(x)
            a_t = 1.0 if sde.name == "VE" else math.exp(-float(sde.beta(t2[0])) * h)  # alpha_i = 1 - beta_i in [1] (~exp(-beta h)); 1 for VE
            step = 2 * a_t * (snr * z.norm(dim=1).mean() / sc.norm(dim=1).mean()) ** 2   # batch means, as in [1]'s code
            x = x + step * sc + (2 * step).sqrt() * z
        path.append(x)
    return (x, torch.stack(path)) if return_path else x


def nfe(method, steps): return {"sde": 1, "ode": 1, "heun": 2, "pc": 2}[method] * steps


def e3():
    ref = DATA.sample(20000)[0]
    RES["e3"] = {}
    models = {}
    for sde in [VP(), VE()]:
        m = EpsMLP()
        t0 = time.time()
        loss = train(m, lambda b, e=sde.t_eps: e + (1 - e) * torch.rand(b), sde.coef, DATA)
        m.eval(); models[sde.name] = m
        torch.save(m.state_dict(), f"/tmp/score_{sde.name}.pt")
        r = {"train_seconds": time.time() - t0, "final_loss": loss, "curves": {}}
        for score_name, sc in [("learned", score_fn(m, sde)), ("true", true_score_fn(sde))]:
            for method in ["sde", "ode", "heun", "pc"]:
                for nf in [10, 20, 50, 100, 200, 1000]:
                    steps = nf // (2 if method in ("heun", "pc") else 1)
                    torch.manual_seed(1)
                    x = sample(sde, sc, 20000, steps, method)
                    w = mode_weights(x, DATA)
                    r["curves"].setdefault(f"{score_name}_{method}", []).append(
                        {"nfe": nf, "sw2": sliced_w2(x, ref), "mode_tv": float(0.5 * (w - DATA.w).abs().sum())})
            print(sde.name, score_name, {k: [round(p["sw2"], 3) for p in v] for k, v in r["curves"].items() if k.startswith(score_name)}, flush=True)
        r["data_sw2_floor"] = sliced_w2(DATA.sample(20000)[0], ref)
        RES["e3"][sde.name] = r
    # trajectories for the figure (VP, learned score, 200 steps)
    torch.manual_seed(2)
    sde = VP()
    _, p_sde = sample(sde, score_fn(models["VP"], sde), 2000, 200, "sde", return_path=True)
    torch.manual_seed(2)
    _, p_ode = sample(sde, score_fn(models["VP"], sde), 2000, 200, "ode", return_path=True)
    torch.save({"sde": p_sde, "ode": p_ode, "ref": ref[:4000]}, "/tmp/score_paths.pt")
    return models


def e3_extra():
    """Noise level of the metric, and the VE ODE with a prior that matches p_1 exactly (exact score)."""
    ref = DATA.sample(20000)[0]
    fl = torch.tensor([sliced_w2(DATA.sample(20000)[0], ref) for _ in range(10)])
    out = {"floor_mean": float(fl.mean()), "floor_std": float(fl.std())}
    class VEMatched(VE):
        def prior(self, n): return DATA.perturbed(1.0, self.smax).sample(n)[0]   # exact p_1 instead of N(0, smax^2 I)
    sde = VEMatched()
    a1, s1 = 1.0, sde.smax
    out["ve_p1_std_vs_prior_std"] = [float(DATA.perturbed(a1, s1).sample(200000)[0].std(0).mean()), s1]
    out["ve_ode_matched_prior"] = []
    for nf in [50, 200, 1000]:
        torch.manual_seed(1)
        out["ve_ode_matched_prior"].append({"nfe": nf, "sw2": sliced_w2(sample(sde, true_score_fn(sde), 20000, nf, "ode"), ref)})
    RES["e3_extra"] = out
    print("E3 extra", out, flush=True)


# ---------------------------------------------------------------- E4: likelihood through the probability-flow ODE
def ode_logp(sde, score, x, steps=400):
    """log p_eps(x) = log p_1(x_1) + int_eps^1 div u(x_t, t) dt, u = f - 1/2 g^2 s. Exact divergence (2-D), RK4."""
    def u_and_div(x, t):
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            f, g2 = sde.f_g2(x, t)
            g2 = g2 if torch.is_tensor(g2) else torch.full((len(x),), g2)
            u = f - 0.5 * g2[:, None] * score(x, t)
            div = sum(torch.autograd.grad(u[:, i].sum(), x, retain_graph=True)[0][:, i] for i in range(2))
        return u.detach(), div.detach()
    ts = torch.linspace(sde.t_eps, 1.0, steps + 1)
    acc = torch.zeros(len(x))
    for i in range(steps):
        t, h = ts[i], float(ts[i + 1] - ts[i])
        T = lambda v: v.expand(len(x))
        k1, d1 = u_and_div(x, T(t))
        k2, d2 = u_and_div(x + 0.5 * h * k1, T(t + 0.5 * h))
        k3, d3 = u_and_div(x + 0.5 * h * k2, T(t + 0.5 * h))
        k4, d4 = u_and_div(x + h * k3, T(t + h))
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        acc = acc + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
    return sde.prior_logp(x) + acc


def e4(models):
    torch.manual_seed(3)
    x = DATA.sample(2000)[0]
    RES["e4"] = {}
    for sde in [VP(), VE()]:
        a, s = sde.coef(torch.tensor([sde.t_eps]))
        pe = DATA.perturbed(float(a), float(s))
        xe = float(a) * x + float(s) * torch.randn_like(x)              # a sample of p_eps (t_eps is not exactly 0)
        RES["e4"][sde.name] = {
            "true_nll": float(-pe.logp_score(xe)[0].mean()),
            "ode_true_score_nll": float(-ode_logp(sde, true_score_fn(sde), xe).mean()),
            "ode_learned_score_nll": float(-ode_logp(sde, score_fn(models[sde.name], sde), xe).mean())}
        print("E4", sde.name, RES["e4"][sde.name], flush=True)


if __name__ == "__main__":
    t0 = time.time()
    e1(); e2()
    models = e3()
    e3_extra()
    e4(models)
    RES["seconds"] = time.time() - t0
    json.dump(RES, open(OUT / "toy_results.json", "w"), indent=1)
    print("done", round(RES["seconds"]), "s")
