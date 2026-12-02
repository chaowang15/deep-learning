"""Toy CPU experiment: why co-speech gestures need a probabilistic generator, and what personal
fine-tuning does to it. Also: how much hand detail survives an 8x spatial VAE.

Task (one audio -> many gestures).
    The audio condition c = (stress time t_s, stress intensity s) fixes WHEN the gesture peaks and
    HOW BIG it is, but not WHICH gesture it is. Three hand-gesture modes share the same audio:
        A  left hand raised (up and slightly out)
        B  right hand spread (out and a bit up)
        C  both hands brought toward the chest centre
    The output is a 2-D wrist trajectory of both hands, T=24 steps -> x in R^96.
    Population (many speakers): P(A,B,C) = (0.4, 0.4, 0.2).
    One person ("me"):          P(A,B,C) = (0.85, 0.10, 0.05), and A is "raise + point" (different shape).

Compared
    (1) MSE regression  f(c) -> x          : collapses to the conditional mean (a blended half-gesture).
    (2) conditional flow matching, Euler    : samples distinct, clean modes (8 steps); 1 Euler step
                                              of an ordinary flow model is the same as the mean.
    (3) fine-tune the flow model on 60 personal clips: the sampled mode distribution moves from the
                                              population mix to the personal habit.
    (4) 8x VAE: average-pool a synthetic 5-finger hand by 8 and count the fingers that are still resolved.

Everything is a mechanism toy, NOT a reproduction of any paper. CPU only, a few seconds.
Run:  python code/avatar/gesture_multimodal_sim.py  ->  assets/upper-body-hand-avatar/gesture_one_to_many.png
"""
import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)
t_start = time.time()
rng = np.random.default_rng(0)
torch.manual_seed(0)

T = 24
REST = np.array([[-0.35, -0.6], [0.35, -0.6]])                  # (hand, xy)
POP_OFFSET = {                                                   # peak offset from rest, (hand, xy)
    "A": np.array([[-0.15, 1.10], [0.00, 0.00]]),
    "B": np.array([[0.00, 0.00], [0.70, 0.50]]),
    "C": np.array([[0.50, 0.30], [-0.50, 0.30]]),
}
ME_OFFSET_A = np.array([[-0.40, 0.85], [0.00, 0.00]])           # personal "raise + point"
MODES = ["A", "B", "C"]
POP_P = np.array([0.4, 0.4, 0.2])
ME_P = np.array([0.85, 0.10, 0.05])


def make_data(n, probs, personal=False, seed=0):
    """Return conditions c (n,2), trajectories x (n,96), mode ids (n,)."""
    r = np.random.default_rng(seed)
    ts = r.uniform(8, 16, n)                                     # stress time (steps)
    s = r.uniform(0.7, 1.3, n)                                   # stress intensity
    mode = r.choice(3, size=n, p=probs)
    tt = np.arange(T)[None, :]
    bump = np.exp(-0.5 * ((tt - ts[:, None]) / 3.5) ** 2)       # (n,T)
    X = np.zeros((n, T, 2, 2))
    for i in range(n):
        off = POP_OFFSET[MODES[mode[i]]]
        if personal and mode[i] == 0:
            off = ME_OFFSET_A
        X[i] = REST[None] + s[i] * bump[i][:, None, None] * off[None]
    X += 0.01 * r.standard_normal(X.shape)
    c = np.stack([(ts - 12) / 4, (s - 1) / 0.3], 1)
    return c.astype(np.float32), X.reshape(n, -1).astype(np.float32), mode


def peak_vec(x):
    """Displacement vector (4,) from rest at the frame of largest total displacement."""
    X = x.reshape(-1, T, 2, 2) - REST[None, None]
    mag = np.linalg.norm(X.reshape(len(X), T, -1), axis=2)
    idx = mag.argmax(1)
    v = X[np.arange(len(X)), idx].reshape(len(X), 4)
    return v, mag.max(1)


TEMPL = {k: v.reshape(4) for k, v in POP_OFFSET.items()}
TEMPL_AMP = {k: np.linalg.norm(v) for k, v in TEMPL.items()}


def classify(x):
    """Mode counts [A,B,C,blended]. Blended = low cosine to every template or tiny amplitude."""
    v, amp = peak_vec(x)
    cos = np.stack([v @ TEMPL[k] / (np.linalg.norm(v, axis=1) + 1e-9) / np.linalg.norm(TEMPL[k]) for k in MODES], 1)
    lab = cos.argmax(1)
    bad = (cos.max(1) < 0.93) | (amp < 0.45)
    lab = np.where(bad, 3, lab)
    return np.bincount(lab, minlength=4) / len(lab), amp


def mlp(i, h, o, depth=3):
    layers, d = [], i
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


# ----------------------------------------------------------------------------- data
c_pop, x_pop, m_pop = make_data(4000, POP_P, seed=1)
c_me, x_me, m_me = make_data(60, ME_P, personal=True, seed=2)
c_te, x_te, _ = make_data(600, POP_P, seed=3)                    # test audio conditions
c_me_te, x_me_te, m_me_te = make_data(600, ME_P, personal=True, seed=4)

xt_pop, ct_pop = torch.tensor(x_pop), torch.tensor(c_pop)

# ----------------------------------------------------------------------------- (1) MSE regression
reg = mlp(2, 192, 96)
opt = torch.optim.Adam(reg.parameters(), 2e-3)
for it in range(1200):
    idx = torch.randint(0, len(xt_pop), (256,))
    loss = ((reg(ct_pop[idx]) - xt_pop[idx]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    x_reg = reg(torch.tensor(c_te)).numpy()

# ----------------------------------------------------------------------------- (2) conditional flow matching
# Motion latent: a frozen linear "motion VAE" (PCA, 8 whitened dims) shared by every stage below, playing
# the role of GestureLSM's RVQ-VAE. Flow matching runs in this latent space, not on raw wrist coordinates.
ZD = 8
mu = x_pop.mean(0)
_, _, Vt = np.linalg.svd(x_pop - mu, full_matrices=False)
PC = Vt[:ZD].T                                                   # (96, ZD)
z_all = (x_pop - mu) @ PC
z_sd = z_all.std(0)


def enc(x):
    return torch.tensor(((x - mu) @ PC / z_sd).astype(np.float32))


def dec(z):
    return (z * z_sd) @ PC.T + mu


zt_pop = enc(x_pop)
flow = mlp(ZD + 1 + 2, 256, ZD)


def fm_step(model, opt, xb, cb):
    x1 = xb
    x0 = torch.randn_like(x1)
    t = torch.rand(len(x1), 1)
    xt = (1 - t) * x0 + t * x1
    v = model(torch.cat([xt, t, cb], 1))
    loss = ((v - (x1 - x0)) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()


opt = torch.optim.Adam(flow.parameters(), 1e-3)
for it in range(2500):
    idx = torch.randint(0, len(zt_pop), (256,))
    fm_step(flow, opt, zt_pop[idx], ct_pop[idx])


@torch.no_grad()
def sample(model, c, steps, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = torch.tensor(c)
    x = torch.randn(len(c), ZD, generator=g)
    for k in range(steps):
        t = torch.full((len(c), 1), k / steps)
        x = x + model(torch.cat([x, t, c], 1)) / steps
    return dec(x.numpy())


x_flow8 = sample(flow, c_te, 8)
x_flow1 = sample(flow, c_te, 1)

# ----------------------------------------------------------------------------- (3) personal fine-tune
flow_me = copy.deepcopy(flow)
opt = torch.optim.Adam(flow_me.parameters(), 5e-4)
xt_me, ct_me = enc(x_me), torch.tensor(c_me)
for it in range(500):
    idx = torch.randint(0, len(xt_me), (32,))
    fm_step(flow_me, opt, xt_me[idx], ct_me[idx])
x_ft = sample(flow_me, c_me_te, 8)
x_base_on_me = sample(flow, c_me_te, 8)

# ----------------------------------------------------------------------------- metrics
def hist(x):
    return classify(x)[0]


h_data = hist(x_te)
h_reg, a_reg = classify(x_reg)
h_f8, a_f8 = classify(x_flow8)
h_f1, a_f1 = classify(x_flow1)
h_me_data = hist(x_me_te)
h_base = hist(x_base_on_me)
h_ft, a_ft = classify(x_ft)
_, a_data = classify(x_te)

# how close is the fine-tuned "mode A" sample to the personal A, vs the population A
v_ft, _ = peak_vec(x_ft)
selA = classify(x_ft)[0]
v_all, amp_all = peak_vec(x_ft)
mask = (v_all @ TEMPL["A"] / (np.linalg.norm(v_all, axis=1) + 1e-9) / np.linalg.norm(TEMPL["A"]) > 0.93) & (amp_all > 0.45)
ends = v_all[mask] / (c_me_te[mask][:, 1:2] * 0.3 + 1.0)         # divide out intensity s
# endpoint of personal A (4-vector) vs population A
err_pop = np.linalg.norm(ends - TEMPL["A"], axis=1).mean()
err_me = np.linalg.norm(ends - ME_OFFSET_A.reshape(4), axis=1).mean()
base_v, base_amp = peak_vec(x_base_on_me)
mask_b = (base_v @ TEMPL["A"] / (np.linalg.norm(base_v, axis=1) + 1e-9) / np.linalg.norm(TEMPL["A"]) > 0.93) & (base_amp > 0.45)
ends_b = base_v[mask_b] / (c_me_te[mask_b][:, 1:2] * 0.3 + 1.0)
err_pop_b = np.linalg.norm(ends_b - TEMPL["A"], axis=1).mean()
err_me_b = np.linalg.norm(ends_b - ME_OFFSET_A.reshape(4), axis=1).mean()

# mean-gesture amplitude of the conditional mean vs a real gesture
mean_amp = a_reg.mean()
real_amp = a_data.mean()

# ----------------------------------------------------------------------------- (4) 8x VAE resolution
def fingers_resolved(s_px, comp=8):
    """5 fingers + 4 gaps of equal width across s_px pixels; area-average by `comp`; count resolved fingers.
    Averaged over `comp` sub-cell phase shifts, because aliasing depends on where the hand sits on the grid."""
    sup = 64
    counts, contrasts = [], []
    for phase in range(comp):
        n = int(round(s_px)) * sup
        prof = np.zeros(n)
        unit = n / 9
        for f in range(5):
            prof[int(2 * f * unit): int((2 * f + 1) * unit)] = 1.0
        prof = np.concatenate([np.zeros(phase * sup), prof, np.zeros(comp * sup)])
        px = prof.reshape(-1, sup).mean(1)                         # image pixels
        m = len(px) // comp
        lat = px[: m * comp].reshape(m, comp).mean(1)              # latent cells
        # a finger is counted when a clearly-"on" cell (>0.65) follows a clearly-"off" cell (<0.35) or the start
        peaks, armed = 0, True
        for v in lat:
            if v > 0.65 and armed:
                peaks += 1
                armed = False
            elif v < 0.35:
                armed = True
        counts.append(peaks)
        contrasts.append(lat[: int(np.ceil((phase + s_px) / comp))].max() - lat[: int(np.ceil((phase + s_px) / comp))].min())
    return float(np.mean(counts)), float(np.mean(contrasts)), int(np.ceil(s_px / comp))


sizes = [24, 40, 56, 72, 96, 128, 192]
res = [fingers_resolved(s) for s in sizes]

# ----------------------------------------------------------------------------- report
names = ["A", "B", "C", "blended"]
def fmt(h):
    return "  ".join("%s=%.2f" % (n, v) for n, v in zip(names, h))

print("mode histogram (A=left raise, B=right spread, C=both to centre, blended=none of them)")
print(" population data      :", fmt(h_data), "| mean peak amp %.2f" % real_amp)
print(" (1) MSE regression   :", fmt(h_reg), "| mean peak amp %.2f" % mean_amp)
print(" (2) flow, 8 Euler    :", fmt(h_f8), "| mean peak amp %.2f" % a_f8.mean())
print("     flow, 1 Euler    :", fmt(h_f1), "| mean peak amp %.2f" % a_f1.mean())
print(" personal data        :", fmt(h_me_data))
print(" (3) base flow on me  :", fmt(h_base))
print("     fine-tuned (500) :", fmt(h_ft), "| mean peak amp %.2f" % a_ft.mean())
print("mode-A endpoint error to population-A / personal-A:  base %.3f / %.3f  ->  fine-tuned %.3f / %.3f"
      % (err_pop_b, err_me_b, err_pop, err_me))
print("8x compression, 5-finger hand (area average proxy for the VAE):")
for s, (p, ct, m) in zip(sizes, res):
    print("  hand %3d px -> %2d latent cells across, fingers resolved %.1f/5, contrast %.2f" % (s, m, p, ct))
print("Nyquist: finger period 2s/9 >= 2*8 px  ->  s >= %.0f px" % (16 * 9 / 2))

# ----------------------------------------------------------------------------- checks
assert abs(h_data[0] - 0.4) < 0.06 and abs(h_data[1] - 0.4) < 0.06
assert h_reg[3] > 0.95 and mean_amp < 0.7 * real_amp            # regression: blended, small amplitude
assert h_f8[:3].sum() > 0.9 and h_f8[3] < 0.1                   # flow: clean modes
assert h_f8.min() >= 0 and h_f8[2] > 0.1 and h_f8[0] > 0.3 and h_f8[1] > 0.3   # all modes covered
assert h_f1[3] > 0.8                                            # 1 Euler step of a plain flow ~ mean
assert h_ft[0] > 0.75 and h_ft[0] > h_base[0] + 0.2             # fine-tune moves toward personal habit
assert err_me < err_pop and err_me < err_me_b                   # and toward the personal shape
assert res[0][0] < 1 and res[-1][0] > 4.5 and res[3][0] > 2                        # fingers lost at small hand size
print("all checks passed, %.1fs" % (time.time() - t_start))

# ----------------------------------------------------------------------------- figure
plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))
col = {0: "#2f5d8a", 1: "#b5651d", 2: "#3f7a4f", 3: "#999999"}


def draw_paths(a, x, title, n=60, labels=None):
    X = x[:n].reshape(-1, T, 2, 2)
    lab = classify(x[:n])[0] if False else None
    v, amp = peak_vec(x[:n])
    cos = np.stack([v @ TEMPL[k] / (np.linalg.norm(v, axis=1) + 1e-9) / np.linalg.norm(TEMPL[k]) for k in MODES], 1)
    lb = np.where((cos.max(1) < 0.93) | (amp < 0.45), 3, cos.argmax(1))
    for i in range(len(X)):
        for h, ls in ((0, "-"), (1, "--")):
            a.plot(X[i, :, h, 0], X[i, :, h, 1], ls, color=col[lb[i]], alpha=0.35, lw=1)
    a.scatter(REST[:, 0], REST[:, 1], marker="s", c="k", s=40, zorder=5)
    a.text(REST[0, 0], REST[0, 1] - 0.14, "L rest", ha="center", fontsize=8)
    a.text(REST[1, 0], REST[1, 1] - 0.14, "R rest", ha="center", fontsize=8)
    a.set_xlim(-1.1, 1.3); a.set_ylim(-0.9, 1.0); a.set_aspect("equal")
    a.set_title(title); a.set_xlabel("wrist x"); a.set_ylabel("wrist y")


draw_paths(ax[0, 0], x_te, "(a) Training data: same audio, three gesture modes\n(solid = left wrist, dashed = right wrist)")
draw_paths(ax[0, 1], x_reg, "(b) MSE regression: collapses to a blended mean gesture\n(peak amplitude %.2f vs %.2f for real gestures)" % (mean_amp, real_amp))
draw_paths(ax[0, 2], x_flow8, "(c) Flow matching, 8 Euler steps: distinct clean modes")
draw_paths(ax[1, 0], x_ft, "(d) After fine-tuning on 60 personal clips:\nmostly the person's own 'raise + point'")

w = 0.16
labels = ["population\ndata", "MSE\nregression", "flow\n8 steps", "flow\n1 step", "personal\ndata", "base flow\non me", "fine-tuned\nflow"]
H = [h_data, h_reg, h_f8, h_f1, h_me_data, h_base, h_ft]
bottom = np.zeros(len(H))
for k, nm in enumerate(["mode A: left raise", "mode B: right spread", "mode C: both to centre", "blended / collapsed"]):
    vals = np.array([h[k] for h in H])
    ax[1, 1].bar(range(len(H)), vals, bottom=bottom, color=col[k], label=nm, width=0.7)
    bottom += vals
ax[1, 1].set_xticks(range(len(H))); ax[1, 1].set_xticklabels(labels, fontsize=7.5)
ax[1, 1].set_ylabel("fraction of generated gestures"); ax[1, 1].set_ylim(0, 1.25)
ax[1, 1].legend(fontsize=7.5, loc="upper center", ncol=2)
ax[1, 1].set_title("(e) Mode distribution of each method")

s_arr = np.array(sizes)
ax[1, 2].plot(s_arr, [r[0] for r in res], "o-", color="#b3402f", label="fingers still resolved after 8x pooling (of 5)")
ax[1, 2].axhline(5, color="grey", ls=":", lw=1)
ax[1, 2].axvline(72, color="#2f5d8a", ls="--", lw=1)
ax[1, 2].text(74, 0.4, "Nyquist limit 72 px (period = 2 cells);\nall 5 fingers reliable from ~96 px", fontsize=8, color="#2f5d8a")
ax[1, 2].set_xlabel("hand width in pixels (input frame)")
ax[1, 2].set_ylabel("resolved fingers")
ax[1, 2].set_ylim(0, 5.8)
a2 = ax[1, 2].twinx()
a2.plot(s_arr, [(s / 8) ** 2 for s in s_arr], "s--", color="#6a4c93", label="latent cells covering the hand")
a2.set_ylabel("latent cells (s/8)^2")
ax[1, 2].set_title("(f) Hand detail under 8x spatial compression")
h1, l1 = ax[1, 2].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
ax[1, 2].legend(h1 + h2, l1 + l2, fontsize=7.5, loc="center right")

fig.suptitle("Toy mechanism experiment: one audio -> many gestures (CPU, numpy/torch; not a paper reproduction)", y=1.0)
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "upper-body-hand-avatar", "gesture_one_to_many.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=130, bbox_inches="tight")
print("saved", os.path.abspath(out))
