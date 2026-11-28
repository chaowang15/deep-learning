"""2-D consistency models for the consistency-models post (CPU, ~8 min).

Teacher: the flow-matching post's 1-Rectified-Flow velocity MLP on 8 Gaussians (/tmp/flow_toy.pt, from
code/flow/toy_exp.py). Path x_t = (1 - t) x0 + t eps (t=0 data, t=1 noise); teacher ODE dx/dt = v_phi(x, t).
Student: f_theta(x, t) = x - t F_theta(x, t)  (f(x, 0) = x by construction).

  CD  consistency distillation: x_hat_{t_n} = one Euler step of the teacher from x_{t_{n+1}}
  CT  consistency training (no teacher): x_hat_{t_n} = (1 - t_n) x0 + t_n eps with the same (x0, eps)
Baselines: teacher Euler with the same number of steps, and 2-Rectified Flow (Reflow) from the flow-matching post.
"""
import copy, json, math, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "flow"))
from toy_exp import VelocityMLP, sample_data, sample_euler, mode_stats  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(4)
OUT = ROOT.parent / "assets" / "consistency-models"
OUT.mkdir(parents=True, exist_ok=True)


def f_theta(net, x, t):
    return x - t[:, None] * net(x, t)                              # f(x, t) = x - t F(x, t)


def ema_(target, net, mu):
    with torch.no_grad():
        for pt, p in zip(target.parameters(), net.parameters()):
            pt.mul_(mu).add_(p, alpha=1 - mu)


def train_cm(mode, teacher, steps=6000, bs=512, lr=3e-4, N=20, mu=0.95, init=None):
    """mode 'cd' (teacher step) or 'ct' (no teacher). N: number of intervals on [0, 1]; for CT N may be a schedule."""
    net = copy.deepcopy(init) if init is not None else VelocityMLP()
    for p in net.parameters():
        p.requires_grad_(True)
    target = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for k in range(steps):
        Nk = N(k) if callable(N) else N
        ts = torch.linspace(0, 1, Nk + 1)
        x0, eps = sample_data(bs), torch.randn(bs, 2)
        n = torch.randint(0, Nk, (bs,))
        t_hi, t_lo = ts[n + 1], ts[n]
        x_hi = (1 - t_hi)[:, None] * x0 + t_hi[:, None] * eps        # x_{t_{n+1}}
        with torch.no_grad():
            if mode == "cd":
                x_lo = x_hi + (t_lo - t_hi)[:, None] * teacher(x_hi, t_hi)   # Euler step of the teacher ODE
            else:
                x_lo = (1 - t_lo)[:, None] * x0 + t_lo[:, None] * eps         # same x0, eps: the conditional path
            tgt = f_theta(target, x_lo, t_lo)
        loss = ((f_theta(net, x_hi, t_hi) - tgt) ** 2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        ema_(target, net, mu(k) if callable(mu) else mu)
    return net


@torch.no_grad()
def cm_sample(net, eps, taus=()):
    """Multistep consistency sampling: x = f(eps, 1); for tau in taus: re-noise to tau, map back with f."""
    x = f_theta(net, eps, torch.ones(len(eps)))
    for tau in taus:
        z = torch.randn_like(x)
        x = f_theta(net, (1 - tau) * x + tau * z, torch.full((len(eps),), tau))
    return x


def sliced_w2(a, b, n_proj=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    th = torch.rand(n_proj, generator=g) * math.pi
    d = torch.stack([th.cos(), th.sin()], 1)
    pa, pb = (a @ d.T).sort(0)[0], (b @ d.T).sort(0)[0]
    return float(((pa - pb) ** 2).mean().sqrt())


if __name__ == "__main__":
    t0 = time.time()
    ck = torch.load("/tmp/flow_toy.pt")
    teacher = VelocityMLP(); teacher.load_state_dict(ck["rf1"]); teacher.eval()
    rf2 = VelocityMLP(); rf2.load_state_dict(ck["rf2"]); rf2.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    models = {}
    models["CD (N=20)"] = train_cm("cd", teacher, N=20, init=teacher)
    print("CD N=20", round(time.time() - t0), "s", flush=True)
    for N in [4, 80]:
        models[f"CD (N={N})"] = train_cm("cd", teacher, N=N, init=teacher)
        print("CD N", N, round(time.time() - t0), "s", flush=True)
    # CT from random init, N doubles 10 -> 80 during training (20000 steps). EMA target (mu = 0.95) worked best here;
    # the iCT setting mu = 0 is kept as a comparison.
    sched = lambda k: min(80, 10 * 2 ** (k // 5000))
    models["CT"] = train_cm("ct", None, steps=20000, lr=1e-3, N=sched, mu=0.95)
    models["CT (mu=0)"] = train_cm("ct", None, steps=20000, lr=1e-3, N=sched, mu=0.0)
    models["CT (N=20 fixed)"] = train_cm("ct", None, steps=20000, lr=1e-3, N=20, mu=0.95)
    print("CT", round(time.time() - t0), "s", flush=True)
    torch.save({k: m.state_dict() for k, m in models.items()}, "/tmp/cm_toy.pt")

    torch.manual_seed(1)
    eps = torch.randn(20000, 2)
    ref = sample_data(20000)
    teacher_end = sample_euler(teacher, eps, 100)                       # the teacher ODE's own endpoint
    res = {"floor": [sliced_w2(sample_data(20000), ref, seed=s) for s in range(5)]}
    def score(x, against_teacher=True):
        near, modes = mode_stats(x)
        r = {"sw2": sliced_w2(x, ref), "near": near, "modes": modes}
        if against_teacher:
            r["dist_to_teacher_ode"] = float((x - teacher_end).norm(dim=1).mean())
        return r
    samples = {}
    for k in [1, 2, 4]:
        res[f"teacher Euler {k}"] = score(sample_euler(teacher, eps, k))
        res[f"2-RF Euler {k}"] = score(sample_euler(rf2, eps, k), against_teacher=False)
        samples[("teacher", k)] = sample_euler(teacher, eps[:3000], k)
        samples[("2-RF", k)] = sample_euler(rf2, eps[:3000], k)
    res["teacher Euler 100"] = score(teacher_end)
    taus = {1: (), 2: (0.5,), 4: (0.75, 0.5, 0.25)}
    for name, m in models.items():
        for k in [1, 2, 4]:
            torch.manual_seed(2)
            x = cm_sample(m, eps, taus[k])
            res[f"{name} {k}"] = score(x, against_teacher=(k == 1))
            samples[(name, k)] = x[:3000]
    res["seconds"] = time.time() - t0
    for k, v in res.items():
        print(k, v if not isinstance(v, dict) else {a: round(b, 3) for a, b in v.items()})
    json.dump(res, open(OUT / "toy_results.json", "w"), indent=1)
    torch.save({f"{a}|{b}": v for (a, b), v in samples.items()} | {"ref": ref[:3000]}, "/tmp/cm_toy_samples.pt")
