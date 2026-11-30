"""GPT-2 forward AND backward in plain NumPy, llm.c style (no autograd).

Every layer is a pair of functions:
  *_forward(inputs, params)  -> out, cache      (cache = what backward needs)
  *_backward(dout, cache)    -> d(inputs), d(params)
The parameter names are the same as gpt2.py / the official checkpoint.

usage:
  python gpt2_numpy.py check    # per-layer + whole-model gradient check vs PyTorch autograd (float64), seconds
  python gpt2_numpy.py train    # NumPy GPT and PyTorch GPT trained side by side on Tiny Shakespeare, ~3 min CPU
Writes ../../assets/gpt2-from-scratch/backprop_*.json
"""
import json, math, os, sys, time

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "../../assets/gpt2-from-scratch")


# ------------------------------------------------------------------ layers
def linear_forward(x, w, b):
    """y = x W^T + b. x [..., in], w [out, in] (nn.Linear layout), b [out]."""
    return x @ w.T + b, (x, w)


def linear_backward(dy, cache):
    x, w = cache
    x2, dy2 = x.reshape(-1, x.shape[-1]), dy.reshape(-1, dy.shape[-1])
    dw = dy2.T @ x2                  # [out, in]: sum over every (b, t) position
    db = dy2.sum(0)                  # bias was added to every position
    dx = dy @ w                      # [..., in]
    return dx, dw, db


def layernorm_forward(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)        # biased variance, like PyTorch
    rstd = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * rstd
    return xhat * w + b, (xhat, rstd, w)


def layernorm_backward(dy, cache):
    xhat, rstd, w = cache
    dw = (dy * xhat).reshape(-1, xhat.shape[-1]).sum(0)
    db = dy.reshape(-1, dy.shape[-1]).sum(0)
    g = dy * w                                            # gradient w.r.t. xhat
    # dx = rstd * (g - mean(g) - xhat * mean(g * xhat))   (eq. in the post)
    dx = rstd * (g - g.mean(-1, keepdims=True) - xhat * (g * xhat).mean(-1, keepdims=True))
    return dx, dw, db


C_GELU = math.sqrt(2.0 / math.pi)


def gelu_forward(x):
    u = C_GELU * (x + 0.044715 * x ** 3)
    t = np.tanh(u)
    return 0.5 * x * (1.0 + t), (x, t)


def gelu_backward(dy, cache):
    x, t = cache
    du_dx = C_GELU * (1.0 + 3 * 0.044715 * x ** 2)
    # d/dx [0.5 x (1 + tanh u)] = 0.5 (1 + t) + 0.5 x (1 - t^2) du/dx
    return dy * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * du_dx)


def softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True)                    # stability: softmax(z) = softmax(z - c)
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)


def attention_forward(qkv, n_head):
    """qkv [B, T, 3C] (output of c_attn) -> y [B, T, C] (input of c_proj)."""
    B, T, C3 = qkv.shape
    C = C3 // 3; hd = C // n_head
    q, k, v = np.split(qkv, 3, axis=-1)
    split = lambda a: a.reshape(B, T, n_head, hd).transpose(0, 2, 1, 3)   # [B, h, T, hd]
    q, k, v = split(q), split(k), split(v)
    scale = 1.0 / math.sqrt(hd)
    s = (q @ k.transpose(0, 1, 3, 2)) * scale             # [B, h, T, T]
    mask = np.triu(np.ones((T, T), dtype=bool), 1)        # True above the diagonal = future
    s = np.where(mask, -np.inf, s)
    p = softmax(s)                                        # future positions get exactly 0
    y = p @ v                                             # [B, h, T, hd]
    y = y.transpose(0, 2, 1, 3).reshape(B, T, C)          # concatenate heads
    return y, (q, k, v, p, scale)


def attention_backward(dy, cache):
    q, k, v, p, scale = cache
    B, h, T, hd = q.shape
    dy = dy.reshape(B, T, h, hd).transpose(0, 2, 1, 3)    # undo the head merge
    dp = dy @ v.transpose(0, 1, 3, 2)                     # y = p v  ->  dp = dy v^T
    dv = p.transpose(0, 1, 3, 2) @ dy                     #              dv = p^T dy
    # softmax backward, row by row: ds = p * (dp - sum_j dp_j p_j)
    ds = p * (dp - (dp * p).sum(-1, keepdims=True))       # masked entries: p = 0 -> ds = 0
    ds *= scale
    dq = ds @ k                                           # s = q k^T -> dq = ds k
    dk = ds.transpose(0, 1, 3, 2) @ q                     #              dk = ds^T q
    merge = lambda a: a.transpose(0, 2, 1, 3).reshape(B, T, h * hd)
    return np.concatenate([merge(dq), merge(dk), merge(dv)], axis=-1)   # [B, T, 3C]


def cross_entropy_forward(logits, targets):
    B, T, V = logits.shape
    p = softmax(logits)
    loss = -np.log(p.reshape(-1, V)[np.arange(B * T), targets.reshape(-1)]).mean()
    return loss, (p, targets)


def cross_entropy_backward(cache):
    p, targets = cache
    B, T, V = p.shape
    dlogits = p.copy().reshape(-1, V)
    dlogits[np.arange(B * T), targets.reshape(-1)] -= 1.0     # softmax - onehot
    return (dlogits / (B * T)).reshape(B, T, V)               # mean over B*T positions


# ------------------------------------------------------------------ the whole model
def gpt_forward_backward(P, idx, targets, n_layer, n_head):
    """P: dict name -> array (names as in gpt2.py). Returns loss and dict of gradients."""
    B, T = idx.shape
    G = {k: np.zeros_like(v) for k, v in P.items()}

    def lin(x, name):                                # linear forward
        return linear_forward(x, P[name + ".weight"], P[name + ".bias"])

    def ln(x, name):                                 # LayerNorm forward
        return layernorm_forward(x, P[name + ".weight"], P[name + ".bias"])

    def lin_back(dy, cache, name):                   # backward, parameter grads go into G
        dx, G[name + ".weight"], G[name + ".bias"] = linear_backward(dy, cache)
        return dx

    def ln_back(dy, cache, name):
        dx, G[name + ".weight"], G[name + ".bias"] = layernorm_backward(dy, cache)
        return dx

    # ---- forward ----
    caches = []
    x = P["transformer.wte.weight"][idx] + P["transformer.wpe.weight"][:T]
    for l in range(n_layer):
        h = f"transformer.h.{l}."
        a, c1 = ln(x, h + "ln_1")
        qkv, c2 = lin(a, h + "attn.c_attn")
        y, c3 = attention_forward(qkv, n_head)
        o, c4 = lin(y, h + "attn.c_proj")
        x = x + o                                    # residual 1
        m, c5 = ln(x, h + "ln_2")
        f, c6 = lin(m, h + "mlp.c_fc")
        g, c7 = gelu_forward(f)
        o2, c8 = lin(g, h + "mlp.c_proj")
        x = x + o2                                   # residual 2
        caches.append((c1, c2, c3, c4, c5, c6, c7, c8))
    xf, cf = ln(x, "transformer.ln_f")
    W_E = P["transformer.wte.weight"]
    logits = xf @ W_E.T                              # lm_head, tied to wte
    loss, cce = cross_entropy_forward(logits, targets)

    # ---- backward: the same steps in reverse order ----
    dlogits = cross_entropy_backward(cce)            # p - onehot
    V, C = W_E.shape
    # first part of dW_E: from the output layer
    G["transformer.wte.weight"] += dlogits.reshape(-1, V).T @ xf.reshape(-1, C)
    dx = ln_back(dlogits @ W_E, cf, "transformer.ln_f")
    for l in reversed(range(n_layer)):
        h = f"transformer.h.{l}."
        c1, c2, c3, c4, c5, c6, c7, c8 = caches[l]
        # residual 2: dx flows unchanged into the MLP branch, then the two paths are added
        dg = lin_back(dx, c8, h + "mlp.c_proj")
        df = gelu_backward(dg, c7)
        dm = lin_back(df, c6, h + "mlp.c_fc")
        dx = dx + ln_back(dm, c5, h + "ln_2")
        # residual 1
        dy = lin_back(dx, c4, h + "attn.c_proj")
        dqkv = attention_backward(dy, c3)
        da = lin_back(dqkv, c2, h + "attn.c_attn")
        dx = dx + ln_back(da, c1, h + "ln_1")
    # second part of dW_E: embedding lookup, scatter-add (repeated ids accumulate)
    np.add.at(G["transformer.wte.weight"], idx, dx)
    G["transformer.wpe.weight"][:T] += dx.sum(0)
    return loss, G


# ------------------------------------------------------------------ AdamW in NumPy
class AdamW:
    def __init__(self, P, lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, weight_decay
        self.m = {k: np.zeros_like(v) for k, v in P.items()}
        self.v = {k: np.zeros_like(v) for k, v in P.items()}
        self.t = 0

    def step(self, P, G, lr):
        self.t += 1
        for k in P:
            if P[k].ndim >= 2:                                       # decay matrices only
                P[k] *= 1 - lr * self.wd
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * G[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * G[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            P[k] -= lr * mh / (np.sqrt(vh) + self.eps)


# ------------------------------------------------------------------ checks
def torch_model(cfg_kw, seed=0):
    import torch
    from gpt2 import GPT, GPTConfig
    torch.manual_seed(seed)
    model = GPT(GPTConfig(**cfg_kw)).double()
    # the official init sets every bias and LN beta to 0 / LN gamma to 1;
    # randomize them so the check also covers those gradients
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.dim() == 1:
                p.add_(0.1 * torch.randn_like(p))
    P = {n: p.detach().numpy().copy() for n, p in model.named_parameters()}   # tied wte appears once
    return model, P


def rel_err(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def check():
    import torch
    import torch.nn.functional as F
    rng = np.random.default_rng(0)
    res = {"layers": {}, "params": {}}

    # ---- 1. each layer alone vs autograd: random input, random upstream gradient ----
    B, T, C, h = 2, 5, 8, 2
    x = rng.standard_normal((B, T, C)); dy = rng.standard_normal((B, T, C))
    w, b = rng.standard_normal(C), rng.standard_normal(C)
    tx, tw, tb = (torch.tensor(a, requires_grad=True) for a in (x, w, b))
    F.layer_norm(tx, (C,), tw, tb, 1e-5).backward(torch.tensor(dy))
    out, c = layernorm_forward(x, w, b); dx, dw, db = layernorm_backward(dy, c)
    res["layers"]["LayerNorm"] = max(rel_err(dx, tx.grad.numpy()), rel_err(dw, tw.grad.numpy()),
                                     rel_err(db, tb.grad.numpy()))

    tx = torch.tensor(x * 3, requires_grad=True)
    F.gelu(tx, approximate="tanh").backward(torch.tensor(dy))
    _, c = gelu_forward(x * 3)
    res["layers"]["GELU (tanh)"] = rel_err(gelu_backward(dy, c), tx.grad.numpy())

    qkv = rng.standard_normal((B, T, 3 * C))
    tq = torch.tensor(qkv, requires_grad=True)
    q, k, v = tq.split(C, dim=2)
    sp = lambda a: a.view(B, T, h, C // h).transpose(1, 2)
    ty = F.scaled_dot_product_attention(sp(q), sp(k), sp(v), is_causal=True)
    ty.transpose(1, 2).reshape(B, T, C).backward(torch.tensor(dy))
    _, c = attention_forward(qkv, h)
    res["layers"]["causal attention (softmax)"] = rel_err(attention_backward(dy, c), tq.grad.numpy())

    V = 11
    z = rng.standard_normal((B, T, V)); tgt = rng.integers(0, V, (B, T))
    tz = torch.tensor(z, requires_grad=True)
    F.cross_entropy(tz.view(-1, V), torch.tensor(tgt).view(-1)).backward()
    _, c = cross_entropy_forward(z, tgt)
    res["layers"]["softmax + cross-entropy"] = rel_err(cross_entropy_backward(c), tz.grad.numpy())

    xl = rng.standard_normal((B, T, 6)); wl = rng.standard_normal((C, 6)); bl = rng.standard_normal(C)
    txl, twl, tbl = (torch.tensor(a, requires_grad=True) for a in (xl, wl, bl))
    F.linear(txl, twl, tbl).backward(torch.tensor(dy))
    _, c = linear_forward(xl, wl, bl); dxl, dwl, dbl = linear_backward(dy, c)
    res["layers"]["Linear"] = max(rel_err(dxl, txl.grad.numpy()), rel_err(dwl, twl.grad.numpy()),
                                  rel_err(dbl, tbl.grad.numpy()))

    # ---- 2. finite differences on the layer formulas (independent of PyTorch) ----
    def fd(f, a, n=20, eps=1e-6):
        g = np.zeros(n)
        for i in range(n):
            old = a.flat[i]
            a.flat[i] = old + eps; lp = f()
            a.flat[i] = old - eps; lm = f()
            a.flat[i] = old
            g[i] = (lp - lm) / (2 * eps)
        return g
    xx = x.copy()
    loss_ln = lambda: (layernorm_forward(xx, w, b)[0] * dy).sum()
    num = fd(loss_ln, xx); ana = layernorm_backward(dy, layernorm_forward(xx, w, b)[1])[0].flat[:20]
    res["fd_layernorm"] = rel_err(ana, num)
    qq = qkv.copy()
    loss_at = lambda: (attention_forward(qq, h)[0] * dy).sum()
    num = fd(loss_at, qq); ana = attention_backward(dy, attention_forward(qq, h)[1]).flat[:20]
    res["fd_attention"] = rel_err(ana, num)

    # ---- 3. the whole GPT: every parameter gradient vs autograd ----
    cfg = dict(block_size=16, vocab_size=50, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    model, P = torch_model(cfg)
    idx = rng.integers(0, 50, (3, 12)); tgt = rng.integers(0, 50, (3, 12))
    _, tloss = model(torch.tensor(idx), torch.tensor(tgt))
    tloss.backward()
    loss, G = gpt_forward_backward(P, idx, tgt, cfg["n_layer"], cfg["n_head"])
    res["loss_numpy"], res["loss_torch"] = float(loss), tloss.item()
    for n, p in model.named_parameters():
        res["params"][n] = rel_err(G[n], p.grad.numpy())

    print("per layer (max relative error vs autograd):")
    for k, v in res["layers"].items():
        print(f"  {k:28s} {v:.1e}")
    print(f"finite differences: LayerNorm {res['fd_layernorm']:.1e}, attention {res['fd_attention']:.1e}")
    print(f"whole GPT: loss numpy {loss:.12f} torch {tloss.item():.12f}")
    worst = max(res["params"].items(), key=lambda kv: kv[1])
    print(f"  {len(res['params'])} parameter tensors, worst {worst[0]} {worst[1]:.1e}")
    for n in ("transformer.wte.weight", "transformer.wpe.weight", "transformer.h.0.ln_1.weight",
              "transformer.h.0.attn.c_attn.weight", "transformer.h.0.mlp.c_fc.weight", "transformer.ln_f.bias"):
        print(f"  {n:40s} {res['params'][n]:.1e}")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "backprop_check.json"), "w"), indent=1)


def train(steps=300):
    """Same init, same batches: NumPy (hand-written backward + NumPy AdamW) vs PyTorch (autograd + torch.optim.AdamW)."""
    import pickle
    import torch
    torch.set_num_threads(4)
    from bpe import BPE
    data = os.environ.get("DATA", "/tmp/data/shakespeare.txt")
    text = open(data, encoding="utf-8").read()
    split = int(0.9 * len(text))
    cache = "/tmp/bpe1024.pkl"
    if os.path.exists(cache):
        tok = pickle.load(open(cache, "rb"))
    else:
        tok = BPE().train(text[:split], 1024); pickle.dump(tok, open(cache, "wb"))
    ids = np.array(tok.encode(text[:split]))
    cfg = dict(block_size=64, vocab_size=1024, n_layer=2, n_head=4, n_embd=64, dropout=0.0)
    model, P = torch_model(cfg, seed=1337)
    opt_t = model.configure_optimizers(weight_decay=0.1, lr=1e-3)
    opt_n = AdamW(P, lr=1e-3)
    B, T, MAX_LR, WARM = 16, 64, 1e-3, 30
    rng = np.random.default_rng(0)
    log = {"cfg": cfg, "steps": [], "numpy": [], "torch": [], "t_numpy": 0.0, "t_torch": 0.0}
    for step in range(steps):
        lr = MAX_LR * min(1.0, (step + 1) / WARM)
        ix = rng.integers(0, len(ids) - T - 1, B)
        x = np.stack([ids[i:i + T] for i in ix]); y = np.stack([ids[i + 1:i + T + 1] for i in ix])
        t0 = time.time()
        loss_n, G = gpt_forward_backward(P, x, y, cfg["n_layer"], cfg["n_head"])
        opt_n.step(P, G, lr)
        t1 = time.time()
        for g in opt_t.param_groups:
            g["lr"] = lr
        _, loss_t = model(torch.tensor(x), torch.tensor(y))
        opt_t.zero_grad(); loss_t.backward(); opt_t.step()
        t2 = time.time()
        log["t_numpy"] += t1 - t0; log["t_torch"] += t2 - t1
        log["steps"].append(step); log["numpy"].append(float(loss_n)); log["torch"].append(loss_t.item())
        if step % 50 == 0 or step == steps - 1:
            print(f"step {step:4d}  numpy {loss_n:.6f}  torch {loss_t.item():.6f}  diff {abs(loss_n - loss_t.item()):.1e}")
    diff = max(abs(np.linalg.norm(P[n] - p.detach().numpy())) for n, p in model.named_parameters())
    log["max_param_diff"] = float(diff)
    print(f"after {steps} steps: max |param_numpy - param_torch| (Frobenius) {diff:.1e}; "
          f"time numpy {log['t_numpy']:.0f}s torch {log['t_torch']:.0f}s")
    json.dump(log, open(os.path.join(OUT, "backprop_train.json"), "w"))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    check() if mode == "check" else train(int(sys.argv[2]) if len(sys.argv) > 2 else 300)
