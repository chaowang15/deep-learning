"""2D toy: 20-step flow-matching teacher -> 2-step students (MSE regression vs DMD) -> 4-bit PTQ vs QAT.

Everything runs on CPU in a few seconds (pure PyTorch, no extra packages):

    /Users/chaowang/Develop/venv_aas/bin/python code/avatar/distill_dmd_toy.py

Target: 4 modes on a ring (a stand-in for "one audio, several plausible motions").
  1. Teacher  : small MLP v(x, t), flow matching, sampled with 20 Euler steps.
  2. Student A: 2-step student trained by plain MSE regression on teacher ODE pairs (CausVid stage 1).
  3. Student B: same student, initialised from A, then DMD with three networks
                (frozen teacher / student G / online fake score) and TTUR 5:1, with the
                Self-Forcing "random exit step" trick for the 2-step rollout.
  4. Fake-quant 4-bit (W4A4, per-channel weights / per-token activations, STE): PTQ vs QAT fine-tuning of student B,
     QAT loss = distillation to the FP student's own outputs.
"""
import copy
import math
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(2)
T0 = time.time()
K, R, SIGMA = 4, 2.0, 0.12
MODES = torch.tensor([[R * math.cos(2 * math.pi * k / K + math.pi / 4),
                       R * math.sin(2 * math.pi * k / K + math.pi / 4)] for k in range(K)])
STEP_T = [1.0, 0.75]  # the 2-step student's noise levels


def sample_target(n):
    k = torch.randint(0, K, (n,))
    return MODES[k] + SIGMA * torch.randn(n, 2)


def blank_ratio(x, thr=4 * SIGMA):
    """fraction of samples farther than 4 sigma from every mode ("blank area" / blur)."""
    d = torch.cdist(x, MODES).min(1).values
    return (d > thr).float().mean().item()


def mode_hist(x):
    d = torch.cdist(x, MODES)
    ok = d.min(1).values <= 4 * SIGMA
    idx = d.argmin(1)
    h = torch.stack([((idx == k) & ok).float().sum() for k in range(K)])
    return (h / len(x)).tolist()


def sliced_w1(a, b, n_proj=64):
    th = torch.randn(n_proj, 2)
    th = th / th.norm(dim=1, keepdim=True)
    pa, pb = (a @ th.T).sort(0).values, (b @ th.T).sort(0).values
    return (pa - pb).abs().mean().item()


# ---------------------------------------------------------------- networks
class QLinear(nn.Linear):
    """Linear with optional fake quantization (weights + input activations) and STE."""
    bits = 0  # 0 = full precision
    act_bits = None  # None -> same as weight bits

    @staticmethod
    def fake_quant(x, bits, per_channel=False):
        qmax = 2 ** (bits - 1) - 1
        amax = x.detach().abs().amax(dim=1, keepdim=True) if per_channel else x.detach().abs().max()
        scale = amax.clamp_min(1e-8) / qmax
        q = torch.clamp(torch.round(x / scale), -qmax - 1, qmax) * scale
        return x + (q - x).detach()  # STE: forward = q, backward = identity

    def forward(self, x):
        if self.bits == 0:
            return super().forward(x)
        ab = self.act_bits or self.bits
        return F.linear(self.fake_quant(x, ab, per_channel=True), self.fake_quant(self.weight, self.bits, per_channel=True), self.bias)


class Net(nn.Module):
    """x_t, t -> x0 prediction. Teacher uses it as velocity net, students as x0 net."""

    def __init__(self, h=128, depth=3):
        super().__init__()
        dims = [3] + [h] * depth
        self.layers = nn.ModuleList([QLinear(dims[i], dims[i + 1]) for i in range(depth)])
        self.out = QLinear(h, 2)

    def set_bits(self, b):
        for m in list(self.layers) + [self.out]:
            m.bits = b
        self.layers[0].act_bits = 8 if b else None  # raw (x, t) input keeps 8-bit activations

    def forward(self, x, t):
        h = torch.cat([x, t.expand(len(x), 1)], 1)
        for l in self.layers:
            h = F.silu(l(h))
        return self.out(h)


# ---------------------------------------------------------------- 1. teacher (flow matching)
def train_teacher(steps=2500, bs=512):
    net = Net(128, 3)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x0 = sample_target(bs)
        eps = torch.randn(bs, 2)
        t = torch.rand(bs, 1)
        xt = (1 - t) * x0 + t * eps
        v = net(xt, t)  # predict v = eps - x0
        loss = F.mse_loss(v, eps - x0)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net


@torch.no_grad()
def teacher_x0(teacher, xt, t):
    """x0_hat = x_t - t * v  (flow matching, x_t = (1-t) x0 + t eps)."""
    return xt - t * teacher(xt, torch.full((1, 1), float(t)) if not torch.is_tensor(t) else t)


@torch.no_grad()
def teacher_sample(teacher, z, n_steps=20, return_traj_at=None):
    x, ts = z.clone(), torch.linspace(1, 0, n_steps + 1)
    traj = {}
    for i in range(n_steps):
        t, s = ts[i], ts[i + 1]
        if return_traj_at is not None and any(abs(float(t) - a) < 1e-6 for a in return_traj_at):
            traj[round(float(t), 3)] = x.clone()
        x = x + (s - t) * teacher(x, t.view(1, 1))
    return (x, traj) if return_traj_at is not None else x


# ---------------------------------------------------------------- 2-step student rollout
def student_rollout(G, z, exit_k=None):
    """2-step sampler. Self-Forcing trick: steps before `exit_k` run under no_grad,
    only the exit step keeps the autograd graph (exit_k=None -> all steps with grad)."""
    x = z
    for k, t in enumerate(STEP_T):
        tt = torch.full((1, 1), t)
        ctx = torch.no_grad() if (exit_k is not None and k < exit_k) else torch.enable_grad()
        with ctx:
            x0 = G(x, tt)
        if exit_k is not None and k == exit_k:
            return x0
        if k + 1 < len(STEP_T):
            s = STEP_T[k + 1]
            x = (1 - s) * x0.detach() + s * torch.randn_like(x0) if exit_k is not None else (1 - s) * x0 + s * torch.randn_like(x0)
    return x0


# ---------------------------------------------------------------- 2. student A: MSE trajectory regression
def make_ode_pairs(teacher, n=40):
    """A SMALL set of (noise -> clean) teacher ODE pairs, like the few-thousand pairs CausVid stores."""
    z = torch.randn(n, 2)
    x_end, traj = teacher_sample(teacher, z, 20, return_traj_at=STEP_T)
    return x_end, traj  # traj[t] = teacher ODE state at noise level t


def train_regression(pairs, steps=400, bs=128):
    x_end, traj = pairs
    G = Net(128, 3)
    opt = torch.optim.Adam(G.parameters(), 1e-3)
    for _ in range(steps):
        idx = torch.randint(0, len(x_end), (bs,))
        # regress x0 from the teacher ODE state at each of the student's noise levels
        loss = sum(F.mse_loss(G(traj[round(t, 3)][idx], torch.full((1, 1), t)), x_end[idx]) for t in STEP_T)
        opt.zero_grad(); loss.backward(); opt.step()
    return G


# ---------------------------------------------------------------- 3. student B: DMD with three networks
def train_dmd(teacher, G_init, iters=4000, ratio=5, bs=512, lr_g=5e-4, lr_f=5e-4, n_t=4):
    G = copy.deepcopy(G_init)
    teacher.requires_grad_(False)  # frozen: no grad, no optimizer state
    fake = copy.deepcopy(teacher)  # s_fake: same arch, init from teacher; predicts v (-> x0) on student samples
    fake.requires_grad_(True)  # ... but unlike the teacher it is trainable (own optimizer below)
    opt_g = torch.optim.Adam(G.parameters(), lr_g, betas=(0.0, 0.999))
    opt_f = torch.optim.Adam(fake.parameters(), lr_f, betas=(0.0, 0.999))

    def noisy(x, t):
        return (1 - t) * x + t * torch.randn_like(x)

    for it in range(iters):
        # ---- fake score (critic) is updated EVERY iteration on detached student samples
        with torch.no_grad():
            x_gen = student_rollout(G, torch.randn(bs, 2), exit_k=int(torch.randint(0, 2, ())))
        t = torch.rand(bs, 1) * 0.96 + 0.02
        eps = torch.randn(bs, 2)
        xt = (1 - t) * x_gen + t * eps
        loss_f = F.mse_loss(fake(xt, t), eps - x_gen)  # flow-matching loss on the student distribution
        opt_f.zero_grad(); loss_f.backward(); opt_f.step()

        # ---- student is updated once every `ratio` iterations (TTUR)
        if it % ratio == 0:
            exit_k = int(torch.randint(0, 2, ()))  # random exit step: only this step carries gradient
            x = student_rollout(G, torch.randn(bs, 2), exit_k=exit_k)
            with torch.no_grad():
                grad = 0.0
                for _ in range(n_t):  # several noise levels per student sample = lower-variance gradient
                    t = torch.rand(bs, 1) * 0.96 + 0.02
                    xt = noisy(x.detach(), t)
                    mu_real = xt - t * teacher(xt, t)
                    mu_fake = xt - t * fake(xt, t)
                    g = mu_fake - mu_real  # direction: push student away from fake, toward real
                    g = g / (x - mu_real).abs().mean(dim=1, keepdim=True).clamp_min(1e-4)  # DMD normaliser
                    grad = grad + torch.nan_to_num(g) / n_t
            loss_g = 0.5 * F.mse_loss(x, (x - grad).detach())  # proxy loss: d loss / d x == grad / N
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()
    return G, fake


# ---------------------------------------------------------------- 4. fake quant: PTQ vs QAT
def qat_finetune(G_fp, bits=4, steps=600, bs=512, lr=3e-4):
    Gq = copy.deepcopy(G_fp)
    Gq.set_bits(bits)
    opt = torch.optim.Adam(Gq.parameters(), lr)
    for _ in range(steps):
        z = torch.randn(bs, 2)
        with torch.no_grad():  # fixed noise per step -> teacher signal = FP student's 2-step output
            x_fp = _rollout_with_noise(G_fp, z, torch.randn(bs, 2))
        x_q = _rollout_with_noise(Gq, z, _last_noise(bs))
        loss = F.mse_loss(x_q, x_fp)
        opt.zero_grad(); loss.backward(); opt.step()
    return Gq


_NOISE = {}


def _last_noise(bs):  # tiny helper so FP and quantized student see the same re-noise
    return _NOISE["n"]


def _rollout_with_noise(G, z, n2):
    _NOISE["n"] = n2
    x0 = G(z, torch.full((1, 1), STEP_T[0]))
    s = STEP_T[1]
    x = (1 - s) * x0 + s * n2
    return G(x, torch.full((1, 1), STEP_T[1]))


@torch.no_grad()
def fixed_noise_error(G_a, G_b, z, n2):
    return F.mse_loss(_rollout_with_noise(G_a, z, n2), _rollout_with_noise(G_b, z, n2)).item()


def main():
    teacher = train_teacher()
    print(f"[teacher] trained in {time.time() - T0:.1f}s")
    z_eval = torch.randn(4000, 2)
    n2_eval = torch.randn(4000, 2)
    ref = sample_target(4000)
    x_teacher = teacher_sample(teacher, z_eval, 20)

    G_reg = train_regression(make_ode_pairs(teacher))
    print(f"[regression] done at {time.time() - T0:.1f}s")
    G_dmd, fake = train_dmd(teacher, G_reg)
    print(f"[dmd] done at {time.time() - T0:.1f}s")

    with torch.no_grad():
        x_reg = _rollout_with_noise(G_reg, z_eval, n2_eval)
        x_dmd = _rollout_with_noise(G_dmd, z_eval, n2_eval)

    # quantization on the DMD student
    G_ptq = copy.deepcopy(G_dmd)
    G_ptq.set_bits(4)  # PTQ: just switch fake-quant on, no training
    G_qat = qat_finetune(G_dmd, 4)
    with torch.no_grad():
        x_ptq = _rollout_with_noise(G_ptq, z_eval, n2_eval)
        x_qat = _rollout_with_noise(G_qat, z_eval, n2_eval)

    rows = {
        "Teacher (20-step)": x_teacher, "MSE regression (2-step)": x_reg, "DMD (2-step)": x_dmd,
        "DMD W4A4 PTQ": x_ptq, "DMD W4A4 QAT": x_qat,
    }
    print(f"{'model':28s} {'blank%':>7s} {'SW1->data':>10s}  mode occupancy")
    res = {}
    for name, x in rows.items():
        res[name] = (blank_ratio(x) * 100, sliced_w1(x, ref))
        print(f"{name:28s} {res[name][0]:7.1f} {res[name][1]:10.3f}  {[round(v, 2) for v in mode_hist(x)]}")
    e_ptq = fixed_noise_error(G_dmd, G_ptq, z_eval, n2_eval)
    e_qat = fixed_noise_error(G_dmd, G_qat, z_eval, n2_eval)
    print(f"output MSE vs FP DMD student (same z, same noise): PTQ={e_ptq:.4f}  QAT={e_qat:.4f}")

    # ------------------------------------------------------------ asserts (the 'code check')
    assert blank_ratio(x_teacher) < 0.08, "teacher should fit the 4 modes"
    assert res["MSE regression (2-step)"][0] > 1.8 * res["DMD (2-step)"][0], "regression should leave more samples in blank area"
    assert res["DMD (2-step)"][1] < 0.6 * res["MSE regression (2-step)"][1], "DMD should match the data much better than regression"
    assert min(mode_hist(x_dmd)) > 0.15, "DMD student should keep all 4 modes"
    assert min(mode_hist(x_reg)) < 0.15, "regression student should lose / starve at least one mode"
    assert e_qat < 0.2 * e_ptq, "QAT must recover most of the PTQ error"
    assert res["DMD W4A4 QAT"][0] < 0.5 * res["DMD W4A4 PTQ"][0], "QAT samples should be back near the modes"

    # ------------------------------------------------------------ figure
    os.makedirs("assets/video-distillation-from-scratch", exist_ok=True)
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.9))
    lim = 3.2
    panels = [
        (x_teacher, f"(a) Teacher, 20-step Euler\nblank area: {res['Teacher (20-step)'][0]:.1f}%", "#2f5d8a"),
        (x_reg, f"(b) 2-step, MSE regression (40 ODE pairs)\nblank area: {res['MSE regression (2-step)'][0]:.1f}%  (mode averaging)", "#b5651d"),
        (x_dmd, f"(c) 2-step, DMD (3 nets, TTUR 5:1)\nblank area: {res['DMD (2-step)'][0]:.1f}%", "#3f7a4f"),
    ]
    for a, (x, title, c) in zip(ax[:3], panels):
        a.scatter(ref[:600, 0], ref[:600, 1], s=5, c="#c9ced6", label="real data", zorder=1)
        a.scatter(x[:1500, 0], x[:1500, 1], s=5, c=c, alpha=.55, label="samples", zorder=2)
        a.scatter(MODES[:, 0], MODES[:, 1], marker="x", c="k", s=60, label="4 true modes", zorder=3)
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect("equal")
        a.set_title(title, fontsize=10.5); a.grid(alpha=.25)
    ax[0].legend(loc="lower left", fontsize=8, markerscale=2)
    labels = ["FP", "PTQ\nW4A4", "QAT\nW4A4"]
    vals = [0.0, e_ptq, e_qat]
    b = ax[3].bar(labels, vals, color=["#8a8f98", "#b5651d", "#3f7a4f"])
    for r_, v in zip(b, vals):
        ax[3].text(r_.get_x() + r_.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=10)
    ax[3].set_title("(d) 4-bit fake quantization on the DMD student\noutput MSE vs FP student (same z, same noise)", fontsize=10.5)
    ax[3].set_ylabel("MSE to FP 2-step output"); ax[3].grid(alpha=.25, axis="y")
    plt.tight_layout()
    plt.savefig("assets/video-distillation-from-scratch/dmd_vs_regression_2step.png", dpi=130)

    fig2, ax2 = plt.subplots(1, 3, figsize=(13, 4.4))
    for a, (x, title) in zip(ax2, [(x_dmd, f"FP DMD student: blank {res['DMD (2-step)'][0]:.0f}%"), (x_ptq, f"W4A4 PTQ: MSE {e_ptq:.3f}, blank {res['DMD W4A4 PTQ'][0]:.0f}%"), (x_qat, f"W4A4 QAT: MSE {e_qat:.3f}, blank {res['DMD W4A4 QAT'][0]:.0f}%")]):
        a.scatter(x[:1500, 0], x[:1500, 1], s=5, c="#6a4c93", alpha=.55)
        a.scatter(MODES[:, 0], MODES[:, 1], marker="x", c="k", s=60)
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect("equal"); a.set_title(title, fontsize=10.5); a.grid(alpha=.25)
    plt.tight_layout()
    plt.savefig("assets/video-distillation-from-scratch/ptq_vs_qat_scatter.png", dpi=130)
    print(f"all checks passed, total {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
