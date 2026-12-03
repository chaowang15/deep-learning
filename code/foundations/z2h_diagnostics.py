"""Training diagnostics inspired by Karpathy's nn-zero-to-hero (makemore series).

Run:  python code/foundations/z2h_diagnostics.py      (a few seconds on CPU)
Figures (English labels only) go to assets/nn-basics/:
  init_and_saturation_diag.png, lr_range_and_bigram.png
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "assets", "nn-basics")
V, BLOCK = 27, 3

# ---------------------------------------------------------------- synthetic data
# A character-level corpus from a random 2nd-order Markov chain (no download needed):
# the next character depends on the last two, so context helps but is not a pure bigram.
rng = np.random.default_rng(0)
T2 = rng.dirichlet(np.full(V, 0.05), size=(V, V))
seq = [0, 1]
for _ in range(60000):
    seq.append(rng.choice(V, p=T2[seq[-2], seq[-1]]))
seq = np.array(seq)
X = torch.from_numpy(np.stack([seq[i:len(seq) - BLOCK + i] for i in range(BLOCK)], 1))
Y = torch.from_numpy(seq[BLOCK:])
N = len(Y)


def make_mlp(out_scale, hidden=100, emb=10, seed=1):
    g = torch.Generator().manual_seed(seed)
    C = torch.randn(V, emb, generator=g)
    W1 = torch.randn(BLOCK * emb, hidden, generator=g) * (5 / 3) / math.sqrt(BLOCK * emb)
    b1 = torch.randn(hidden, generator=g) * 0.01
    W2 = torch.randn(hidden, V, generator=g) * out_scale
    b2 = torch.randn(V, generator=g) * out_scale
    ps = [C, W1, b1, W2, b2]
    for p in ps:
        p.requires_grad_(True)
    return ps


def mlp_loss(ps, xb, yb):
    C, W1, b1, W2, b2 = ps
    h = torch.tanh(C[xb].view(len(xb), -1) @ W1 + b1)
    return F.cross_entropy(h @ W2 + b2, yb)


def train(ps, steps, lr, bs=32, seed=2):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(steps):
        ix = torch.randint(0, N, (bs,), generator=g)
        loss = mlp_loss(ps, X[ix], Y[ix])
        for p in ps:
            p.grad = None
        loss.backward()
        for p in ps:
            p.data -= lr * p.grad
        out.append(loss.item())
    return np.array(out)


def smooth(a, k):
    return np.convolve(a, np.ones(k) / k, mode="valid")


uniform = math.log(V)

# ------------------------------------------------ (a) hockey-stick initial loss
bad = make_mlp(out_scale=1.0)
good = make_mlp(out_scale=0.01)
good[4].data.zero_()
l_bad_0 = mlp_loss(bad, X[:2048], Y[:2048]).item()
l_good_0 = mlp_loss(good, X[:2048], Y[:2048]).item()
loss_bad = train(bad, 1000, 0.1)
loss_good = train(good, 1000, 0.1)
print(f"[a] -ln(1/V) = {uniform:.3f}; initial loss: bad = {l_bad_0:.2f}, good = {l_good_0:.3f}")
print(f"[a] mean loss of first 50 steps: bad = {loss_bad[:50].mean():.2f}, "
      f"good = {loss_good[:50].mean():.2f}; last 50: bad = {loss_bad[-50:].mean():.2f}, "
      f"good = {loss_good[-50:].mean():.2f}")
assert abs(l_good_0 - uniform) < 0.1 and l_bad_0 > 3 * uniform
assert loss_bad[:50].mean() > loss_good[:50].mean() + 2

# ------------------------------------ (b) saturation / dead neurons, deep tanh MLP
DEPTH, WIDTH = 6, 100


def forward_acts(gain, xb, bias_std=0.0):
    g = torch.Generator().manual_seed(3)
    h = torch.randn(len(xb), WIDTH, generator=g)
    acts = []
    for _ in range(DEPTH):
        W = torch.randn(WIDTH, WIDTH, generator=g) * gain / math.sqrt(WIDTH)
        h = torch.tanh(h @ W + torch.randn(WIDTH, generator=g) * bias_std)
        acts.append(h)
    return acts


stats = {}
for name, gain, bstd in [("Too large (gain 8.0)", 8.0, 6.0), ("Kaiming/tanh (gain 5/3)", 5 / 3, 0.0)]:
    acts = forward_acts(gain, X[:1000], bstd)
    last = acts[-1]
    sat = (last.abs() > 0.97).float().mean().item()
    dead = ((last.abs() > 0.97).float().mean(0) > 0.9).float().mean().item()
    gradfac = (1 - last ** 2).mean().item()
    stats[name] = (last, sat, dead, gradfac)
    print(f"[b] {name}: saturated |t|>0.97 = {sat*100:.1f}%, dead neurons = {dead*100:.1f}%, "
          f"mean(1-t^2) = {gradfac:.3f}")
assert stats["Too large (gain 8.0)"][1] > 0.5 > stats["Kaiming/tanh (gain 5/3)"][1]
assert stats["Too large (gain 8.0)"][3] < 0.5 * stats["Kaiming/tanh (gain 5/3)"][3]

# -------------------------- (c) update/data ratio per layer along training
g = torch.Generator().manual_seed(4)
dims = [BLOCK * 10, 100, 100, 100, 100, V]
emb = torch.randn(V, 10, generator=g)
Ws = [torch.randn(dims[i], dims[i + 1], generator=g) * ((5 / 3) if i < 4 else 0.1)
      / math.sqrt(dims[i]) for i in range(5)]
ps = [emb] + Ws
for p in ps:
    p.requires_grad_(True)
lr, ratios = 0.1, []
gg = torch.Generator().manual_seed(5)
for step in range(300):
    ix = torch.randint(0, N, (32,), generator=gg)
    h = emb[X[ix]].view(32, -1)
    for i, W in enumerate(Ws):
        h = h @ W
        if i < 4:
            h = torch.tanh(h)
    loss = F.cross_entropy(h, Y[ix])
    for p in ps:
        p.grad = None
    loss.backward()
    ratios.append([math.log10((lr * W.grad.std() / W.data.std()).item()) for W in Ws])
    for p in ps:
        p.data -= lr * p.grad
ratios = np.array(ratios)
print("[c] mean log10(update/data) per layer (step 50-300):",
      np.round(ratios[50:].mean(0), 2))
assert ratios[50:, :4].mean() > -4.5 and ratios[50:, :4].mean() < -1.5

fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
ax = axs[0]
ax.plot(smooth(loss_bad, 5), color="tab:red", label="output layer too large (W2 x 1.0)")
ax.plot(smooth(loss_good, 5), color="tab:blue", label="scaled down (W2 x 0.01, b2 = 0)")
ax.axhline(uniform, color="k", ls="--", lw=1, label=r"uniform guess $-\ln(1/V)$ = %.2f" % uniform)
ax.set_xlabel("training step"); ax.set_ylabel("loss (5-step moving avg)")
ax.set_title("(a) Hockey-stick initial loss"); ax.set_ylim(0, max(10, loss_bad[:5].max() * 1.05))
ax.annotate(f"initial loss {l_bad_0:.1f}", (0, l_bad_0), (250, l_bad_0 * 0.9),
            arrowprops=dict(arrowstyle="->"), color="tab:red")
ax.legend(fontsize=8)
ax = axs[1]
cols = {"Too large (gain 8.0)": "tab:red", "Kaiming/tanh (gain 5/3)": "tab:blue"}
for name, (last, sat, dead, gf) in stats.items():
    ax.hist(last.flatten().numpy(), bins=60, range=(-1, 1), alpha=0.55, color=cols[name],
            label=f"{name}: saturated {sat*100:.0f}%, dead neurons {dead*100:.0f}%")
ax.set_xlabel(f"tanh activation (layer {DEPTH} of {DEPTH})"); ax.set_ylabel("count")
ax.set_yscale("log"); ax.set_title("(b) Activation histogram and dead neurons"); ax.legend(fontsize=8, loc="lower center")
ax = axs[2]
cmap = plt.get_cmap("viridis")
for i in range(5):
    lab = f"layer {i + 1}" + (" (output)" if i == 4 else "")
    ax.plot(smooth(ratios[:, i], 5), color=cmap(i / 5), label=lab)
ax.axhline(-3, color="k", ls="--", lw=1, label="1e-3 reference (-3.0)")
ax.set_xlabel("training step"); ax.set_ylabel(r"$\log_{10}$(update / data)")
ax.set_title("(c) Update-to-data ratio per layer"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "init_and_saturation_diag.png"), dpi=170)
plt.close(fig)

# ------------------------------------------------------------ LR range test
lm = make_mlp(0.01)
lm[4].data.zero_()
steps, lo, hi = 1000, -3.0, 1.0
lrs = np.logspace(lo, hi, steps)
gl = torch.Generator().manual_seed(6)
losses = []
for s in range(steps):
    ix = torch.randint(0, N, (64,), generator=gl)
    loss = mlp_loss(lm, X[ix], Y[ix])
    for p in lm:
        p.grad = None
    loss.backward()
    for p in lm:
        p.data -= lrs[s] * p.grad
    losses.append(loss.item())
    if not math.isfinite(losses[-1]) or losses[-1] > 50:
        break
losses = np.array(losses)
sm = smooth(losses, 15)
lx = np.log10(lrs[7:7 + len(sm)])
imin = int(np.argmin(sm))
slope = np.gradient(sm, lx)
isteep = int(np.argmax(sm < sm[0] - 0.5 * (sm[0] - sm[imin])))
lr_steep, lr_min = lx[isteep], lx[imin]
print(f"[lr] loss halfway-down point at log10(lr) = {lr_steep:.2f}, min loss at {lr_min:.2f} "
      f"(loss {sm[imin]:.3f}); suggested lr ~ {10 ** lr_steep:.3f} - {10 ** lr_min:.3f}")
assert sm[imin] < sm[0] - 0.3 and lr_steep < lr_min - 0.5

# -------------------------------------------- Bigram counts == one-layer network
T1 = rng.dirichlet(np.full(V, 4.0), size=V)
s1 = [0]
for _ in range(300000):
    s1.append(rng.choice(V, p=T1[s1[-1]]))
s1 = np.array(s1)
counts = np.zeros((V, V))
np.add.at(counts, (s1[:-1], s1[1:]), 1)
assert (counts > 0).all()
Pc = counts / counts.sum(1, keepdims=True)
nll_count = -(counts * np.log(Pc)).sum() / counts.sum()
Wn = np.zeros((V, V))                      # one-hot @ W == W[i]; full-batch gradient descent
gaps, perr = [], []
for it in range(4000):
    Z = Wn - Wn.max(1, keepdims=True)
    P = np.exp(Z) / np.exp(Z).sum(1, keepdims=True)
    nll = -(counts * np.log(P)).sum() / counts.sum()
    gaps.append(nll - nll_count)
    perr.append(np.abs(P - Pc).max())
    # dL/dz = p - y, averaged over all samples; counts aggregate identical inputs
    grad = (P * counts.sum(1, keepdims=True) - counts) / counts.sum()
    assert np.abs(grad.sum(1)).max() < 1e-12     # rows of dL/dz sum to 0
    Wn -= 8.0 * grad
gaps, perr = np.array(gaps), np.array(perr)
print(f"[bigram] count NLL = {nll_count:.5f}, NN NLL = {nll_count + gaps[-1]:.5f}, "
      f"gap = {gaps[-1]:.2e}, max |P_nn - P_count| = {perr[-1]:.2e}")
assert gaps[-1] < 1e-4 and perr[-1] < 5e-3 and (gaps > -1e-9).all()

# L2 pull toward uniform ~ add-k smoothing
ent = []
for lam in [0.0, 1e-4, 1e-3, 1e-2]:
    W2_ = np.zeros((V, V))
    for it in range(1500):
        Z = W2_ - W2_.max(1, keepdims=True)
        P = np.exp(Z) / np.exp(Z).sum(1, keepdims=True)
        W2_ -= 60.0 * ((P * counts.sum(1, keepdims=True) - counts) / counts.sum() + lam * W2_)
    ent.append(-(P * np.log(P)).sum(1).mean())
print("[bigram] mean row entropy vs L2 lambda (0,1e-4,1e-3,1e-2):", np.round(ent, 3),
      f"(uniform = {uniform:.3f})")
assert all(a < b for a, b in zip(ent, ent[1:]))

fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax = axs[0]
ax.plot(lx, np.convolve(losses, np.ones(1), "valid")[7:7 + len(sm)], color="lightgray", lw=1,
        label="raw loss")
ax.plot(lx, sm, color="tab:blue", label="smoothed loss")
ax.axvspan(lr_steep, lr_min, color="tab:green", alpha=0.2,
           label=f"good range: lr = {10 ** lr_steep:.2f} to {10 ** lr_min:.2f} (halfway-down to minimum)")
ax.axvline(lr_min, color="tab:red", ls=":", lw=1.2, label="loss minimum: edge of divergence")
ax.axvline(lr_steep, color="tab:green", ls="--", lw=1)
ax.set_ylim(sm.min() * 0.8, min(6, sm.max() * 1.1))
ax.set_xlabel(r"$\log_{10}$(learning rate)"); ax.set_ylabel("loss")
ax.set_title("(a) LR range test"); ax.legend(fontsize=8)
ax = axs[1]
ax.semilogy(np.maximum(gaps, 1e-12), color="tab:blue", label="NLL gap (NN - counting)")
ax.semilogy(perr, color="tab:orange", label=r"max |$P_{nn}$ - $P_{count}$|")
ax.axhline(1e-4, color="k", ls="--", lw=1, label="1e-4")
ax.set_xlabel("gradient descent step"); ax.set_ylabel("error")
ax.set_title("(b) Bigram counting vs one-layer network")
ax.text(0.03, 0.08, f"NLL counting = {nll_count:.4f}\nNLL network  = {nll_count + gaps[-1]:.4f}",
        transform=ax.transAxes, ha="left", fontsize=9, family="monospace")
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "lr_range_and_bigram.png"), dpi=170)
plt.close(fig)
print("all assertions passed")
