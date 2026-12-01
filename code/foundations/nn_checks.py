"""Numerical checks, small experiments and figures for the nn-basics post.

Run:  python code/foundations/nn_checks.py      (about 1-2 minutes on CPU)
Figures go to assets/nn-basics/.
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
torch.manual_seed(0)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "assets", "nn-basics")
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
    print(f"{'OK ' if ok else 'BAD'} {name}: {a:.6f} vs {b:.6f}")
    assert ok, name


# ---------- 1. linear layer, activations ----------
lin = nn.Linear(4, 3)
x = torch.randn(5, 4)
close((lin(x) - (x @ lin.weight.T + lin.bias)).abs().max(), 0, 1e-6, "Linear = x W^T + b")
print("    Linear weight shape", tuple(lin.weight.shape))
W1, W2 = torch.randn(4, 8), torch.randn(8, 3)
close((x @ W1 @ W2 - x @ (W1 @ W2)).abs().max(), 0, 1e-5, "two linear layers collapse to one")
z = torch.linspace(-3, 3, 7)
close((F.gelu(z) - z * 0.5 * (1 + torch.erf(z / math.sqrt(2)))).abs().max(), 0, 1e-6, "GELU = x Phi(x)")
close((F.silu(z) - z * torch.sigmoid(z)).abs().max(), 0, 1e-6, "SiLU = x sigmoid(x)")

fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=150)
zz = torch.linspace(-4, 4, 400)
for f, name, c, ls in [(torch.sigmoid, "sigmoid", "#98a2b3", "-"), (torch.tanh, "tanh", "#667085", "--"),
                       (F.relu, "ReLU", "#2a6fdb", "-"), (F.gelu, "GELU", "#e0662b", "-"), (F.silu, "SiLU", "#12a150", "--")]:
    ax.plot(zz, f(zz), label=name, color=c, ls=ls, lw=1.8)
ax.axhline(0, color="#d0d5dd", lw=0.8); ax.axvline(0, color="#d0d5dd", lw=0.8)
ax.set_ylim(-1.3, 4); ax.legend(frameon=False, fontsize=9, ncol=5, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "activations.png")); plt.close(fig)

# ---------- 2. softmax, CE ----------
logits = torch.tensor([1000.0, 1001.0, 1002.0])
naive = torch.exp(logits) / torch.exp(logits).sum()
print("    naive softmax on large logits:", naive.tolist())
stable = torch.exp(logits - logits.max()) / torch.exp(logits - logits.max()).sum()
close((stable - torch.softmax(logits, 0)).abs().max(), 0, 1e-7, "stable softmax")
lg = torch.randn(6, 10); y = torch.randint(0, 10, (6,))
ce_manual = -(lg.log_softmax(-1)[torch.arange(6), y]).mean()
close(ce_manual, F.cross_entropy(lg, y), 1e-6, "cross_entropy = -log_softmax[y]")
onehot = F.one_hot(y, 10).float()
close(-(onehot * lg.log_softmax(-1)).sum(-1).mean(), F.cross_entropy(lg, y), 1e-6, "CE with one-hot")
eps_ls = 0.1
soft = onehot * (1 - eps_ls) + eps_ls / 10
close(-(soft * lg.log_softmax(-1)).sum(-1).mean(), F.cross_entropy(lg, y, label_smoothing=eps_ls), 1e-6, "label smoothing")
big = torch.tensor([30.0]); t1 = torch.tensor([0.0])
print("    BCE(sigmoid(30), 0) naive:", F.binary_cross_entropy(torch.sigmoid(big), t1).item(),
      " with logits:", F.binary_cross_entropy_with_logits(big, t1).item())

# ---------- 3. backprop by hand ----------
B, Din, H, Dout = 8, 5, 16, 3
x = torch.randn(B, Din); y = torch.randint(0, Dout, (B,))
W1 = torch.randn(Din, H, requires_grad=True); b1 = torch.zeros(H, requires_grad=True)
W2 = torch.randn(H, Dout, requires_grad=True); b2 = torch.zeros(Dout, requires_grad=True)
h_pre = x @ W1 + b1; h = h_pre.relu(); logit = h @ W2 + b2
loss = F.cross_entropy(logit, y); loss.backward()
with torch.no_grad():
    d_logit = (logit.softmax(-1) - F.one_hot(y, Dout)) / B        # dL/dlogit
    dW2 = h.T @ d_logit; db2 = d_logit.sum(0)
    dh = d_logit @ W2.T
    dh_pre = dh * (h_pre > 0)
    dW1 = x.T @ dh_pre; db1 = dh_pre.sum(0)
for g_m, g_a, n in [(dW2, W2.grad, "dW2"), (db2, b2.grad, "db2"), (dW1, W1.grad, "dW1"), (db1, b1.grad, "db1")]:
    close((g_m - g_a).abs().max(), 0, 1e-5, f"manual backprop {n}")
# gradients accumulate
w = torch.tensor(2.0, requires_grad=True)
(w * 3).backward(); (w * 3).backward()
close(w.grad, 6.0, 1e-6, "grad accumulates without zero_grad")

# ---------- 4. initialization: activation std through depth ----------
def act_std(init, act, depth=30, width=512):
    h = torch.randn(4096, width)
    for _ in range(depth):
        Wt = torch.empty(width, width)
        if init == "N(0,0.01)":
            nn.init.normal_(Wt, std=0.01)
        elif init == "N(0,1)":
            nn.init.normal_(Wt, std=1.0)
        elif init == "Xavier":
            nn.init.xavier_normal_(Wt)
        elif init == "Kaiming":
            nn.init.kaiming_normal_(Wt, nonlinearity="relu")
        h = act(h @ Wt.T)
    return h.std().item()


init_rows = []
for init in ["N(0,0.01)", "N(0,1)", "Xavier", "Kaiming"]:
    r = (act_std(init, torch.tanh), act_std(init, F.relu))
    init_rows.append((init, *r))
    print(f"    init {init:>10}: std after 30 layers  tanh {r[0]:.3g}   relu {r[1]:.3g}")

# ---------- 5. optimizers ----------
p0 = torch.randn(10)
grads = [torch.randn(10) for _ in range(20)]
lr, b1_, b2_, eps, wd = 1e-2, 0.9, 0.999, 1e-8, 0.1
p_t = p0.clone().requires_grad_(True)
opt = torch.optim.AdamW([p_t], lr=lr, betas=(b1_, b2_), eps=eps, weight_decay=wd)
p_m = p0.clone(); m = torch.zeros(10); v = torch.zeros(10)
for t, g in enumerate(grads, 1):
    p_t.grad = g.clone(); opt.step()
    p_m = p_m - lr * wd * p_m                       # decoupled weight decay
    m = b1_ * m + (1 - b1_) * g
    v = b2_ * v + (1 - b2_) * g * g
    m_hat = m / (1 - b1_ ** t); v_hat = v / (1 - b2_ ** t)
    p_m = p_m - lr * m_hat / (v_hat.sqrt() + eps)
close((p_m - p_t.detach()).abs().max(), 0, 1e-6, "manual AdamW = torch.optim.AdamW")

# warmup + cosine schedule
total, warm, base = 1000, 100, 1e-3
def lr_at(s):
    if s < warm:
        return base * (s + 1) / warm
    prog = (s - warm) / (total - warm)
    return base * 0.5 * (1 + math.cos(math.pi * prog))
fig, ax = plt.subplots(figsize=(5.6, 2.6), dpi=150)
ax.plot(range(total), [lr_at(s) for s in range(total)], color="#2a6fdb", lw=2)
ax.axvline(warm, color="#d0d5dd", ls="--", lw=1)
ax.text(warm + 10, base * 0.05, tr("warmup 结束", "end of warmup"), color="#667085", fontsize=9)
ax.set_xlabel("step"); ax.set_ylabel("learning rate")
fig.tight_layout(); fig.savefig(figpath("warmup-cosine.png")); plt.close(fig)

# EMA
ema_w, w_ = 0.0, 1.0
for _ in range(100):
    ema_w = 0.99 * ema_w + 0.01 * w_
close(ema_w, 1 - 0.99 ** 100, 1e-9, "EMA closed form")

# ---------- 6. dropout ----------
d = nn.Dropout(0.3)
xx = torch.ones(1_000_000)
d.train(); out = d(xx)
close(out.mean(), 1.0, 3e-3, "dropout keeps the mean (inverted scaling)")
close(out.max(), 1 / 0.7, 1e-5, "kept units scaled by 1/(1-p)")
d.eval(); close((d(xx) - xx).abs().max(), 0, 0, "dropout is identity in eval")

# ---------- 7. convolution ----------
def conv_out(n, k, s=1, p=0, dil=1):
    return (n + 2 * p - dil * (k - 1) - 1) // s + 1
for (n, k, s, p) in [(32, 3, 1, 1), (32, 3, 2, 1), (64, 4, 2, 1), (28, 5, 1, 0)]:
    real = nn.Conv2d(1, 1, k, s, p)(torch.zeros(1, 1, n, n)).shape[-1]
    close(conv_out(n, k, s, p), real, 0, f"conv out size n={n},k={k},s={s},p={p}")
conv = nn.Conv2d(3, 8, 3, padding=1)
print("    Conv2d(3,8,3) params:", sum(p.numel() for p in conv.parameters()), "= 8*3*3*3 + 8 =", 8 * 27 + 8)
xi = torch.randn(2, 3, 10, 10)
cols = F.unfold(xi, 3, padding=1)                                   # (B, 27, 100)
y_unf = (conv.weight.view(8, -1) @ cols + conv.bias[:, None]).view(2, 8, 10, 10)
close((y_unf - conv(xi)).abs().max(), 0, 1e-5, "conv = unfold + matmul")

# receptive field of stacked convs
def receptive(layers):
    r, j = 1, 1
    for k, s in layers:
        r += (k - 1) * j; j *= s
    return r
print("    receptive field: 3x conv3 =", receptive([(3, 1)] * 3), "; conv3,s2 x4 =", receptive([(3, 2)] * 4))

# transposed conv
def tconv_out(n, k, s=1, p=0, op=0, dil=1):
    return (n - 1) * s - 2 * p + dil * (k - 1) + op + 1
for (n, k, s, p, op) in [(2, 3, 1, 0, 0), (5, 3, 1, 1, 0), (2, 3, 2, 0, 0), (3, 3, 2, 1, 0), (16, 4, 2, 1, 0), (16, 3, 2, 1, 1)]:
    real = nn.ConvTranspose2d(1, 1, k, s, p, output_padding=op)(torch.zeros(1, 1, n, n)).shape[-1]
    close(tconv_out(n, k, s, p, op), real, 0, f"tconv out size n={n},k={k},s={s},p={p},op={op}")
# transposed conv is the adjoint (= gradient) of conv: <conv(x), y> = <x, tconv(y)>
cw = torch.randn(4, 3, 3, 3)
xa = torch.randn(1, 3, 9, 9)
ya = torch.randn(1, 4, 5, 5)
lhs = (F.conv2d(xa, cw, stride=2, padding=1) * ya).sum()
rhs = (xa * F.conv_transpose2d(ya, cw, stride=2, padding=1)).sum()
close(lhs, rhs, 1e-3, "<conv x, y> = <x, conv_transpose y>")
# not an inverse
x_rec = F.conv_transpose2d(F.conv2d(xa, cw, stride=2, padding=1), cw, stride=2, padding=1)
print(f"    conv_transpose(conv(x)) relative error vs x: {((x_rec - xa).norm() / xa.norm()):.2f} (not an inverse)")

# checkerboard
ones = torch.ones(1, 1, 6, 6)
ct3 = F.conv_transpose2d(ones, torch.ones(1, 1, 3, 3), stride=2)
ct4 = F.conv_transpose2d(ones, torch.ones(1, 1, 4, 4), stride=2)
rc = F.conv2d(F.interpolate(ones, scale_factor=2, mode="nearest"), torch.ones(1, 1, 3, 3) / 9, padding=1)
print("    k3 s2 values:", sorted(set(ct3[0, 0, 2:-2, 2:-2].flatten().tolist())),
      " k4 s2 interior:", sorted(set(ct4[0, 0, 2:-2, 2:-2].flatten().tolist())))
fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.8), dpi=150)
for a_, img, t in [(axs[0], ct3, tr("转置卷积 k=3, s=2", "transposed conv k=3, s=2")),
                     (axs[1], ct4, tr("转置卷积 k=4, s=2", "transposed conv k=4, s=2")),
                     (axs[2], rc, tr("最近邻放大 + 3×3 卷积", "nearest upsample + 3×3 conv"))]:
    a_.imshow(img[0, 0], cmap="Greys", vmin=0); a_.set_title(t, fontsize=9); a_.set_xticks([]); a_.set_yticks([])
fig.tight_layout(); fig.savefig(figpath("checkerboard.png")); plt.close(fig)

# ---------- 9. normalization ----------
xb = torch.randn(8, 6, 5, 5) * 3 + 1
bn = nn.BatchNorm2d(6); ln = nn.LayerNorm([6, 5, 5], elementwise_affine=False); gn = nn.GroupNorm(2, 6, affine=False)
bn.train()
m_bn = xb.mean((0, 2, 3), keepdim=True); v_bn = xb.var((0, 2, 3), unbiased=False, keepdim=True)
close(((xb - m_bn) / (v_bn + 1e-5).sqrt() - bn(xb)).abs().max(), 0, 1e-4, "BatchNorm: stats over (B,H,W)")
m_ln = xb.mean((1, 2, 3), keepdim=True); v_ln = xb.var((1, 2, 3), unbiased=False, keepdim=True)
close(((xb - m_ln) / (v_ln + 1e-5).sqrt() - ln(xb)).abs().max(), 0, 1e-4, "LayerNorm: stats over (C,H,W)")
xg = xb.view(8, 2, 3, 5, 5)
m_gn = xg.mean((2, 3, 4), keepdim=True); v_gn = xg.var((2, 3, 4), unbiased=False, keepdim=True)
close((((xg - m_gn) / (v_gn + 1e-5).sqrt()).view_as(xb) - gn(xb)).abs().max(), 0, 1e-4, "GroupNorm: stats per group")
tok = torch.randn(2, 7, 16)
rms_manual = tok / tok.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
rms = nn.RMSNorm(16, eps=1e-6, elementwise_affine=False)
close((rms_manual - rms(tok)).abs().max(), 0, 1e-5, "RMSNorm")
# BN train vs eval
bn2 = nn.BatchNorm1d(4); bn2.train()
for _ in range(200):
    bn2(torch.randn(32, 4) * 2 + 5)
print("    BN running_mean ~", [round(v, 2) for v in bn2.running_mean.tolist()], " running_var ~", [round(v, 2) for v in bn2.running_var.tolist()])
single = torch.tensor([[5.0, 5.0, 5.0, 5.0]])
bn2.eval(); print("    BN eval on one sample:", [round(v, 3) for v in bn2(single)[0].tolist()])
bn2.train()
try:
    bn2(single)
except ValueError as e:
    print("    BN train on batch of 1 ->", str(e)[:60])

# ---------- 8. depth: plain vs residual vs residual+LayerNorm on spirals ----------
def spirals(n=2000, k=3, noise=0.15, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.rand(n, generator=g) * 3 * math.pi + 0.5
    lab = torch.randint(0, k, (n,), generator=g)
    ang = t + lab * 2 * math.pi / k
    xy = torch.stack([t * torch.cos(ang), t * torch.sin(ang)], 1) / 5
    return xy + noise * torch.randn(n, 2, generator=g) / 5 * t[:, None] ** 0.5, lab


Xs, Ys = spirals()
Xv, Yv = spirals(seed=1)


class Block(nn.Module):
    def __init__(self, w, residual, norm):
        super().__init__()
        self.norm = nn.LayerNorm(w) if norm else nn.Identity()
        self.fc = nn.Linear(w, w)
        self.residual = residual

    def forward(self, h):
        out = F.relu(self.fc(self.norm(h)))
        return h + out if self.residual else out


class Net(nn.Module):
    def __init__(self, depth, residual=False, norm=False, w=64):
        super().__init__()
        self.inp = nn.Linear(2, w)
        self.blocks = nn.Sequential(*[Block(w, residual, norm) for _ in range(depth)])
        self.out = nn.Linear(w, 3)

    def forward(self, x):
        return self.out(self.blocks(self.inp(x)))


def train(net, opt_name="adam", lr=1e-3, steps=1500, seed=0):
    torch.manual_seed(seed)
    opt = {"sgd": lambda: torch.optim.SGD(net.parameters(), lr=lr),
           "momentum": lambda: torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9),
           "adam": lambda: torch.optim.Adam(net.parameters(), lr=lr)}[opt_name]()
    hist = []
    for s in range(steps):
        idx = torch.randint(0, len(Xs), (128,))
        loss = F.cross_entropy(net(Xs[idx]), Ys[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 25 == 0:
            with torch.no_grad():
                hist.append(F.cross_entropy(net(Xs), Ys).item())
    with torch.no_grad():
        acc = (net(Xv).argmax(-1) == Yv).float().mean().item()
    return hist, acc


depth_res = {}
for name, kw in [("plain", {}), ("residual", {"residual": True}), ("residual + LayerNorm", {"residual": True, "norm": True})]:
    for depth in [4, 32]:
        torch.manual_seed(0)
        net = Net(depth, **kw)
        # first-layer gradient norm at init
        loss = F.cross_entropy(net(Xs), Ys); loss.backward()
        g0 = net.inp.weight.grad.norm().item(); net.zero_grad()
        hist, acc = train(net)
        depth_res[(name, depth)] = (hist, acc, g0)
        print(f"    depth {depth:>2} {name:>20}: grad@inp {g0:.2e}, final train loss {hist[-1]:.3f}, val acc {acc:.3f}")

fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=150)
cols = {"plain": "#98a2b3", "residual": "#2a6fdb", "residual + LayerNorm": "#e0662b"}
for (name, depth), (hist, acc, _) in depth_res.items():
    if depth == 32:
        ax.plot([i * 25 for i in range(len(hist))], hist, color=cols[name], lw=2, label=tr(f"{name}（val acc {acc:.2f}）", f"{name} (val acc {acc:.2f})"))
ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("train loss (log)"); ax.set_title(tr("32 层 MLP，三分类螺旋数据", "32-layer MLP, 3-class spiral data"), fontsize=10)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(figpath("depth-residual.png")); plt.close(fig)

# optimizers on a 4-layer residual MLP
opt_res = {}
for name, lr in [("sgd", 0.1), ("momentum", 0.1), ("adam", 1e-3)]:
    torch.manual_seed(0)
    hist, acc = train(Net(4, residual=True), name, lr)
    opt_res[name] = (hist, acc)
    print(f"    optimizer {name:>8} lr={lr}: final loss {hist[-1]:.3f}, val acc {acc:.3f}")
fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=150)
for (name, (hist, acc)), c in zip(opt_res.items(), ["#98a2b3", "#2a6fdb", "#e0662b"]):
    lab = {"sgd": "SGD lr=0.1", "momentum": "SGD+momentum lr=0.1", "adam": "Adam lr=1e-3"}[name]
    ax.plot([i * 25 for i in range(len(hist))], hist, color=c, lw=2, label=f"{lab}（val acc {acc:.2f}）")
ax.set_xlabel("step"); ax.set_ylabel("train loss"); ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "optimizers.png")); plt.close(fig)

# ---------- 10. linear autoencoder vs PCA ----------
torch.manual_seed(0)
Z = torch.randn(4000, 3)
Amix = torch.randn(3, 20)
Xae = Z @ Amix + 0.05 * torch.randn(4000, 20)
Xae = Xae - Xae.mean(0)
U, S, Vh = torch.linalg.svd(Xae, full_matrices=False)
for k in [2, 3]:
    pca_err = ((Xae - Xae @ Vh[:k].T @ Vh[:k]) ** 2).mean().item()
    enc, dec = nn.Linear(20, k, bias=False), nn.Linear(k, 20, bias=False)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-2)
    for _ in range(3000):
        loss = ((dec(enc(Xae)) - Xae) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"    k={k}: PCA recon MSE {pca_err:.5f}, linear AE recon MSE {loss.item():.5f}")
    close(loss.item(), pca_err, 2e-3 * max(1, pca_err * 10), f"linear AE matches PCA, k={k}")

# ---------- 10b. tiny U-Net shapes ----------
class TinyUNet(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        self.e1 = nn.Sequential(nn.Conv2d(1, c, 3, padding=1), nn.GroupNorm(4, c), nn.SiLU())
        self.e2 = nn.Sequential(nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), nn.GroupNorm(8, 2 * c), nn.SiLU())
        self.mid = nn.Sequential(nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.GroupNorm(8, 2 * c), nn.SiLU())
        self.up = nn.ConvTranspose2d(2 * c, c, 4, stride=2, padding=1)
        self.d1 = nn.Sequential(nn.Conv2d(2 * c, c, 3, padding=1), nn.GroupNorm(4, c), nn.SiLU())
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        h1 = self.e1(x)               # (B, c, 28, 28)
        h2 = self.e2(h1)              # (B, 2c, 14, 14)
        h = self.mid(h2)
        h = self.up(h)                # (B, c, 28, 28)
        h = torch.cat([h, h1], 1)     # skip connection: (B, 2c, 28, 28)
        return self.out(self.d1(h))


print("    TinyUNet out:", tuple(TinyUNet()(torch.randn(2, 1, 28, 28)).shape))

# ---------- 11. embedding ----------
emb = nn.Embedding(10, 4)
ids = torch.tensor([3, 7, 3])
close((emb(ids) - F.one_hot(ids, 10).float() @ emb.weight).abs().max(), 0, 1e-6, "Embedding = one_hot @ W")
rnn = nn.RNN(4, 5, batch_first=True)
seq = torch.randn(1, 6, 4)
out, hN = rnn(seq)
h_ = torch.zeros(5)
for t in range(6):
    h_ = torch.tanh(seq[0, t] @ rnn.weight_ih_l0.T + rnn.bias_ih_l0 + h_ @ rnn.weight_hh_l0.T + rnn.bias_hh_l0)
close((h_ - hN[0, 0]).abs().max(), 0, 1e-5, "RNN cell equation")
print("all nn checks passed")
