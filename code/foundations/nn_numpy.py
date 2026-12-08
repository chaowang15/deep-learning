"""NumPy-from-scratch implementations shown side by side with PyTorch in the nn-basics post.

Each `# %% <section>` cell is one code block on the page (same text). Cells run in one shared
namespace, top to bottom, the way a reader would paste them into a notebook.

Run:  python code/foundations/nn_numpy.py        (about 10 seconds on CPU)
Writes assets/nn-basics/overfit.png.
"""
import math
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "assets", "nn-basics")

CELLS = r'''
# %% 1.1
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

# ---------- NumPy ----------
# x: (..., d_in)，W: (d_out, d_in)，b: (d_out,)
def linear(x, W, b):
    return x @ W.T + b                # 式 (1)；前面的维度都当作 batch

# ---------- PyTorch ----------
lin = nn.Linear(4, 3)
# (B, N, d_in)：一个 batch 的 token 序列
x = torch.randn(2, 5, 4)
print(lin.weight.shape)               # torch.Size([3, 4])：(d_out, d_in)

# ---------- 对照 ----------
W, b = lin.weight.detach().numpy(), lin.bias.detach().numpy()
# 输出：~1e-7（float32 舍入）
print(np.abs(linear(x.numpy(), W, b) - lin(x).detach().numpy()).max())

# %% 1.2
# ---------- NumPy ----------
def relu(z):
    return np.maximum(0, z)

def mlp(x, W1, b1, W2, b2):           # 式 (2)，σ 取 ReLU
    return linear(relu(linear(x, W1, b1)), W2, b2)

# ---------- PyTorch ----------
net = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))
x = torch.randn(5, 4)

# ---------- 对照：把 PyTorch 的参数拿出来，用 NumPy 再算一遍 ----------
W1, b1, W2, b2 = [p.detach().numpy() for p in net.parameters()]
# 输出：~1e-7
print(np.abs(mlp(x.numpy(), W1, b1, W2, b2) - net(x).detach().numpy()).max())

# %% 1.3
# ---------- NumPy ----------
def sigmoid(z): return 1 / (1 + np.exp(-z))
# 即 np.tanh
def tanh(z):    return (np.exp(z) - np.exp(-z)) / (np.exp(z) + np.exp(-z))
def silu(z):    return z * sigmoid(z)
# NumPy 没有 erf，用 tanh 近似；精确版 z·Φ(z) 可用 scipy.special.erf
def gelu(z):
    u = np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)
    return 0.5 * z * (1 + np.tanh(u))
def swiglu(x, Wa, Wb):                # 式 (3)，σ 取 SiLU
    return (x @ Wa) * silu(x @ Wb)

# ---------- PyTorch ----------
z = np.linspace(-3, 3, 7, dtype=np.float32); zt = torch.from_numpy(z)
pairs = [(sigmoid, torch.sigmoid), (tanh, torch.tanh), (relu, F.relu),
         (silu, F.silu), (gelu, lambda t: F.gelu(t, approximate="tanh"))]
for f_np, f_pt in pairs:
    # 输出：都在 1e-7 量级
    print(f_np.__name__, np.abs(f_np(z) - f_pt(zt).numpy()).max())
# 输出：精确与近似相差约 4e-4
print((F.gelu(zt) - F.gelu(zt, approximate="tanh")).abs().max())
x, Wa, Wb = torch.randn(5, 4), torch.randn(4, 8), torch.randn(4, 8)
ref = (x @ Wa) * F.silu(x @ Wb)
print(np.abs(swiglu(x.numpy(), Wa.numpy(), Wb.numpy()) - ref.numpy()).max())

# %% 2.1
# ---------- NumPy ----------
def softmax(z, axis=-1, tau=1.0):
    z = z / tau                                       # 温度 τ
    # 式 (5)：先减最大值，exp 不会溢出
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)        # 式 (4)

# log softmax = z - log Σ e^z（log-sum-exp）
def log_softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))

# ---------- PyTorch ----------
logits = np.array([[1000.0, 1001.0, 1002.0],
                   [1.0, 2.0, 3.0]], dtype=np.float32)
lt = torch.from_numpy(logits)
with np.errstate(over="ignore", invalid="ignore"):
    # 输出 [nan nan nan]：直接取指数，溢出成 inf/inf
    print(np.exp(logits[0]) / np.exp(logits[0]).sum())
print(softmax(logits))   # 两行都是 [0.090 0.245 0.665]
print(np.abs(softmax(logits) - torch.softmax(lt, -1).numpy()).max())   # 0
# 输出：0
print(np.abs(log_softmax(logits) - torch.log_softmax(lt, -1).numpy()).max())
# 输出：τ 小更尖锐，τ 大更平坦
print(softmax(logits[1], tau=0.5), softmax(logits[1], tau=2.0))

# %% 2.2
# ---------- NumPy ----------
# z: (B, K) logits，y: (B,) 整数标签，eps: 标签平滑 ε
def cross_entropy(z, y, eps=0.0):
    B, K = z.shape
    target = np.full((B, K), eps / K)        # 式 (7)：每个类别先分到 ε/K
    # 正确类别再加 1-ε；eps=0 时就是 one-hot
    target[np.arange(B), y] += 1 - eps
    # 式 (6)，再对 batch 取平均
    return -(target * log_softmax(z)).sum(axis=1).mean()

# ---------- PyTorch ----------
z = np.random.randn(6, 10).astype(np.float32)
y = np.random.randint(0, 10, 6)
zt, yt = torch.from_numpy(z), torch.from_numpy(y)
print(cross_entropy(z, y), F.cross_entropy(zt, yt).item())   # 相等
# 相等
print(cross_entropy(z, y, eps=0.1),
      F.cross_entropy(zt, yt, label_smoothing=0.1).item())

# %% 2.3
# ---------- NumPy ----------
def bce_with_logits(z, y):                   # 式 (8) 化简后的稳定形式
    return (np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))).mean()
def mse(y_hat, y): return ((y_hat - y) ** 2).mean()
def l1(y_hat, y):  return np.abs(y_hat - y).mean()
def huber(y_hat, y, delta=1.0):              # |r| < δ 时是平方，否则是线性
    r = np.abs(y_hat - y)
    return np.where(r < delta, 0.5 * r**2, delta * (r - 0.5 * delta)).mean()

# ---------- PyTorch ----------
z = np.array([30.0, -2.0, 0.5], dtype=np.float32)
y = np.array([0.0, 0.0, 1.0], dtype=np.float32)
zt, yt = torch.from_numpy(z), torch.from_numpy(y)
# 都是 10.20
print(bce_with_logits(z, y),
      F.binary_cross_entropy_with_logits(zt, yt).item())
# 输出：33.53：sigmoid(30) 舍入成 1，log 0 被截断成 -100
print(F.binary_cross_entropy(torch.sigmoid(zt), yt).item())
a = np.random.randn(100).astype(np.float32)
b = 3 * np.random.randn(100).astype(np.float32)
at, bt = torch.from_numpy(a), torch.from_numpy(b)
print(mse(a, b) - F.mse_loss(at, bt).item(),
      l1(a, b) - F.l1_loss(at, bt).item(),
      huber(a, b) - F.huber_loss(at, bt, delta=1.0).item())   # 都 ≈ 0

# %% 3.1
rng = np.random.default_rng(0)
B, Din, H, K = 8, 5, 16, 3
x, y = rng.standard_normal((B, Din)), rng.integers(0, K, B)
W1, b1 = rng.standard_normal((Din, H)) * 0.5, np.zeros(H)
W2, b2 = rng.standard_normal((H, K)) * 0.5, np.zeros(K)

# ---------- NumPy：前向 + 手写反向 ----------
def forward_backward(W1, b1, W2, b2):
    h_pre = x @ W1 + b1                          # 式 (10)
    h = np.maximum(0, h_pre)
    z = h @ W2 + b2
    p = softmax(z)
    loss = -np.log(p[np.arange(B), y]).mean()
    # (softmax(z) - onehot(y)) / B
    dz = p.copy(); dz[np.arange(B), y] -= 1; dz /= B
    # 输入转置 × 输出梯度；偏置对 batch 求和
    dW2, db2 = h.T @ dz, dz.sum(0)
    dh = dz @ W2.T                               # 输出梯度 × 权重转置
    # ReLU：只有 h_pre > 0 的位置有梯度
    dh_pre = dh * (h_pre > 0)
    dW1, db1 = x.T @ dh_pre, dh_pre.sum(0)
    return loss, [dW1, db1, dW2, db2]

loss, grads = forward_backward(W1, b1, W2, b2)

# ---------- 对照 1：有限差分的数值梯度 ----------
def numerical_grad(param, i, eps=1e-5):          # (L(θ+ε) - L(θ-ε)) / 2ε
    old = param.flat[i]
    param.flat[i] = old + eps; lp = forward_backward(W1, b1, W2, b2)[0]
    param.flat[i] = old - eps; lm = forward_backward(W1, b1, W2, b2)[0]
    param.flat[i] = old
    return (lp - lm) / (2 * eps)
print(max(abs(numerical_grad(W1, i) - grads[0].flat[i])   # ~1e-10
          for i in range(W1.size)))

# ---------- 对照 2：PyTorch autograd ----------
P = [torch.tensor(a, requires_grad=True) for a in (W1, b1, W2, b2)]
h = (torch.tensor(x) @ P[0] + P[1]).relu()
F.cross_entropy(h @ P[2] + P[3], torch.tensor(y)).backward()
# 输出：~1e-17
print(max(np.abs(g - p.grad.numpy()).max() for g, p in zip(grads, P)))

# %% 3.3
# ---------- NumPy ----------
def clip_grad_norm(grads, c):                    # 式 (11)
    # 所有参数梯度拼成一个向量后的 L2 范数
    total = np.sqrt(sum((g ** 2).sum() for g in grads))
    scale = min(1.0, c / (total + 1e-6))
    return [g * scale for g in grads], total

# ---------- PyTorch ----------
gs = [np.random.randn(3, 4), np.random.randn(5)]
params = [torch.zeros(g.shape, dtype=torch.float64, requires_grad=True)
          for g in gs]
for p, g in zip(params, gs):
    p.grad = torch.tensor(g)
# 原地缩放 .grad，返回缩放前的范数
total_pt = torch.nn.utils.clip_grad_norm_(params, 1.0)
clipped, total = clip_grad_norm(gs, 1.0)
print(total, total_pt.item())                                # 相等
# 输出：0
print(max(np.abs(a - p.grad.numpy()).max() for a, p in zip(clipped, params)))

# %% 3.4
import math

class Value:
    """一个标量节点。data 是数值，grad 是 ∂L/∂(本节点)，
    _backward 负责把 grad 传给输入节点。"""
    def __init__(self, data, parents=()):
        self.data, self.grad = float(data), 0.0
        self._parents, self._backward = parents, lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))
        def _backward():                         # ∂(a+b)/∂a = ∂(a+b)/∂b = 1
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))
        def _backward():                         # ∂(ab)/∂a = b，∂(ab)/∂b = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))
        def _backward():                         # tanh'(u) = 1 - tanh(u)²
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    __radd__, __rmul__ = __add__, __mul__        # 支持 2 * a、1 + a

    def backward(self):
        order, seen = [], set()
        # 拓扑排序：一个节点排在它的所有输入之后
        def visit(v):
            if v not in seen:
                seen.add(v)
                for p in v._parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0                          # ∂L/∂L = 1
        # 从输出往输入走，每个节点的 grad 此时已经收齐
        for v in reversed(order):
            v._backward()

# ---------- 用 Value 搭一个"神经元"：L = tanh(w1·x1 + w2·x2 + b)·x1 ----
x1, x2 = Value(2.0), Value(-1.0)
w1, w2, b = Value(0.3), Value(-0.5), Value(0.1)
# x1 用了两次，它的梯度是两条路径之和
L = (w1 * x1 + w2 * x2 + b).tanh() * x1
L.backward()

# ---------- PyTorch ----------
t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
     for k, v in dict(x1=2.0, x2=-1.0, w1=0.3, w2=-0.5, b=0.1).items()}
Lt = torch.tanh(t["w1"] * t["x1"] + t["w2"] * t["x2"] + t["b"]) * t["x1"]
Lt.backward()
for name, v in dict(x1=x1, x2=x2, w1=w1, w2=w2, b=b).items():
    print(name, v.grad, t[name].grad.item())     # 两列相同

# %% 4.1
rng = np.random.default_rng(0)
# n 个输入穿过 L 层宽度 d 的网络
def final_std(std_of, act, L=30, d=512, n=4096):
    h = rng.standard_normal((n, d))
    for _ in range(L):
        W = rng.standard_normal((d, d)) * std_of(d)   # 权重 ~ N(0, s²)
        h = act(h @ W)
    return h.std()

inits = {"N(0, 0.01²)": lambda d: 0.01,
         "N(0, 1)":     lambda d: 1.0,
         "Xavier":      lambda d: np.sqrt(2 / (d + d)),   # 2/(d_in+d_out)
         "Kaiming":     lambda d: np.sqrt(2 / d)}         # 方差 2/d_in
with np.errstate(over="ignore", invalid="ignore"):
    for name, std_of in inits.items():
        t, r = final_std(std_of, np.tanh), final_std(std_of, relu)
        print(f"{name:12s} tanh {t:.2g}   relu {r:.2g}")

# ---------- PyTorch：内置的初始化函数，标准差和上面的公式一致 ----------
# 形状 (d_out, d_in)，fan_in = 512
w = torch.empty(512, 512)
print(nn.init.xavier_normal_(w).std().item(), np.sqrt(2 / 1024))
print(nn.init.kaiming_normal_(w, nonlinearity="relu").std().item(),
      np.sqrt(2 / 512))

# %% 5.1
# ---------- NumPy ----------
class SGD:
    def __init__(self, lr, momentum=0.0):
        self.lr, self.beta, self.m = lr, momentum, 0.0
    def step(self, theta, g):
        # 式 (14)；momentum=0 时就是式 (13)
        self.m = self.beta * self.m + g
        return theta - self.lr * self.m

class AdamW:                                     # weight_decay=0 时就是 Adam
    def __init__(self, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0):
        self.lr, self.eps, self.wd = lr, eps, weight_decay
        self.b1, self.b2 = betas
        self.m = self.v = 0.0
        self.t = 0
    def step(self, theta, g):
        self.t += 1
        # 式 (16)：解耦的 weight decay
        theta = theta - self.lr * self.wd * theta
        # 式 (15)：一阶矩
        self.m = self.b1 * self.m + (1 - self.b1) * g
        # 二阶矩（逐元素平方）
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        m_hat = self.m / (1 - self.b1 ** self.t)                  # 偏差修正
        v_hat = self.v / (1 - self.b2 ** self.t)
        return theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

# ---------- 对照：同一串梯度，分别交给 NumPy 版和 torch.optim ----------
theta0, grads = np.random.randn(10), [np.random.randn(10) for _ in range(20)]
pairs = [(SGD(0.1, momentum=0.9),
          lambda p: torch.optim.SGD([p], lr=0.1, momentum=0.9)),
         (AdamW(1e-2, weight_decay=0.1),
          lambda p: torch.optim.AdamW([p], lr=1e-2, weight_decay=0.1))]
for ours, make_theirs in pairs:
    theta, p = theta0.copy(), torch.tensor(theta0, requires_grad=True)
    theirs = make_theirs(p)
    for g in grads:
        theta = ours.step(theta, g)
        p.grad = torch.tensor(g); theirs.step()
    # 输出：~1e-16
    print(type(ours).__name__, np.abs(theta - p.detach().numpy()).max())

# %% 5.2
import math

def lr_at(step, total=1000, warm=100, base=1e-3):       # 式 (17)
    if step < warm:
        # 从第 0 步开始，所以用 step+1
        return base * (step + 1) / warm
    progress = (step - warm) / (total - warm)            # 0 → 1
    return base * 0.5 * (1 + math.cos(math.pi * progress))

# ---------- PyTorch：LambdaLR 返回的是"相对 base 学习率的倍数" ----------
opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1e-3)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s) / 1e-3)
lrs = []
for s in range(1000):
    lrs.append(opt.param_groups[0]["lr"])
    # 每个训练步调用一次 sched.step()
    opt.step(); sched.step()
print(max(abs(a - lr_at(s)) for s, a in enumerate(lrs)))   # ~1e-19

# %% 6.2
rng = np.random.default_rng(1)
f = lambda x: np.sin(2 * np.pi * x)                          # 真实函数
# 10 个训练点
x_tr = np.sort(rng.uniform(0, 1, 10))
y_tr = f(x_tr) + 0.2 * rng.standard_normal(10)
# 200 个验证点
x_va = rng.uniform(0, 1, 200)
y_va = f(x_va) + 0.2 * rng.standard_normal(200)
# 9 次多项式：10 个参数 θ_0..θ_9
feats = lambda x: np.stack([x ** k for k in range(10)], axis=1)

# 最小化 (1/n)Σ(预测 - y)² + λ‖θ‖²，闭式解 θ = (XᵀX + nλI)⁻¹ Xᵀy
def fit(lam):
    X = feats(x_tr)
    n = len(x_tr)
    return np.linalg.solve(X.T @ X + n * lam * np.eye(10), X.T @ y_tr)

for lam in [0, 1e-6, 1e-4, 1e-2, 1]:
    th = fit(lam)
    tr = ((feats(x_tr) @ th - y_tr) ** 2).mean()
    va = ((feats(x_va) @ th - y_va) ** 2).mean()
    norm = np.linalg.norm(th)
    print(f"λ={lam:<6g} train {tr:.3f}  val {va:.3f}  ‖θ‖ {norm:.3g}")

# %% 6.2b
# 用梯度下降时，L2 正则只是在梯度上多加一项 λθ；
# 对 SGD 来说它和 weight decay 完全等价
theta, g, lr, lam = np.random.randn(5), np.random.randn(5), 0.1, 0.01
# 损失里加 (λ/2)‖θ‖²，梯度多出 λθ
step_l2 = theta - lr * (g + lam * theta)
# 先把 θ 缩小一点，再走梯度
step_wd = (1 - lr * lam) * theta - lr * g
print(np.abs(step_l2 - step_wd).max())                  # 0

# %% 6.3
# ---------- NumPy ----------
def dropout(h, p, training, rng=np.random.default_rng(0)):
    if not training or p == 0:
        return h                                        # 推理时什么都不做
    # 掩码 m：每个位置以概率 1-p 为 1（保留）
    m = rng.random(h.shape) >= p
    # 式 (19)：保留的值放大 1/(1-p)
    return h * m / (1 - p)

# ---------- PyTorch ----------
h = np.ones(1_000_000, dtype=np.float32)
out = dropout(h, 0.3, training=True)
# 输出：≈1.0（期望不变）, 1.4286 = 1/(1-0.3), ≈0.3
print(out.mean(), out.max(), (out == 0).mean())
d = nn.Dropout(0.3); ht = torch.from_numpy(h)
d.train(); o = d(ht)
# 输出和上面的 NumPy 版一致（随机数不同，数值略有差别）
print(o.mean().item(), o.max().item(), (o == 0).float().mean().item())
d.eval()
# 输出 True True：推理时两者都是恒等映射
print(d(ht).equal(ht), np.array_equal(dropout(h, 0.3, training=False), h))

# %% 7.1
# ---------- NumPy：按式 (20) 直接写四重循环 ----------
# x: (C_in, H, W_)，W: (C_out, C_in, k, k)，b: (C_out,)
def conv2d_loop(x, W, b, s=1, pad=0):
    C_out, C_in, k, _ = W.shape
    # 上下左右各补 pad 圈 0
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    H_out = (x.shape[1] - k) // s + 1                   # 式 (21)，d = 1
    W_out = (x.shape[2] - k) // s + 1
    y = np.zeros((C_out, H_out, W_out))
    for o in range(C_out):
        for i in range(H_out):
            for j in range(W_out):
                # (C_in, k, k)
                patch = x[:, s*i : s*i + k, s*j : s*j + k]
                # 对 c、u、v 三个下标求和
                y[o, i, j] = b[o] + (W[o] * patch).sum()
    return y

# ---------- NumPy：im2col，每个邻域展开成一列，卷积变成一次矩阵乘法 ----
def conv2d_im2col(x, W, b, s=1, pad=0):
    C_out, C_in, k, _ = W.shape
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    H_out = (x.shape[1] - k) // s + 1
    W_out = (x.shape[2] - k) // s + 1
    # cols: (C_in·k·k, H_out·W_out)，每列是一个输出位置对应的邻域
    cols = np.stack([x[:, s*i : s*i + k, s*j : s*j + k].ravel()
                     for i in range(H_out) for j in range(W_out)], axis=1)
    y = W.reshape(C_out, -1) @ cols + b[:, None]     # (C_out, H_out·W_out)
    return y.reshape(C_out, H_out, W_out)

# ---------- PyTorch ----------
conv = nn.Conv2d(3, 8, 3, stride=2, padding=1)
x = torch.randn(1, 3, 10, 10)
W, b = conv.weight.detach().numpy(), conv.bias.detach().numpy()
y_pt = conv(x).detach().numpy()[0]                           # (8, 5, 5)
print(np.abs(conv2d_loop(x.numpy()[0], W, b, 2, 1) - y_pt).max())     # ~1e-7
print(np.abs(conv2d_im2col(x.numpy()[0], W, b, 2, 1) - y_pt).max())   # ~1e-7
print(sum(p.numel() for p in conv.parameters()))   # 224 = 8·3·3·3 + 8

# %% 7.2
# ---------- NumPy ----------
# x: (C, H, W_)，H、W_ 能被 k 整除；窗口不重叠（stride = k）
def maxpool2d(x, k=2):
    C, H, W_ = x.shape
    return x.reshape(C, H // k, k, W_ // k, k).max(axis=(2, 4))
def avgpool2d(x, k=2):
    C, H, W_ = x.shape
    return x.reshape(C, H // k, k, W_ // k, k).mean(axis=(2, 4))

# ---------- PyTorch ----------
x = torch.randn(1, 4, 8, 8)
# 输出：0
print(np.abs(maxpool2d(x.numpy()[0]) - F.max_pool2d(x, 2).numpy()[0]).max())
# 输出：~1e-8
print(np.abs(avgpool2d(x.numpy()[0]) - F.avg_pool2d(x, 2).numpy()[0]).max())

# %% 7.3
# ---------- NumPy：每个输入像素把"自己的值 × 核"叠加到输出的 k×k 区域 ----
# y: (C_out, h, w)，W: (C_out, C_in, k, k)，与对应卷积同一个核
def conv_transpose2d(y, W, s=1, pad=0):
    C_out, C_in, k, _ = W.shape
    _, h, w = y.shape
    full = np.zeros((C_in, (h - 1) * s + k, (w - 1) * s + k))
    for i in range(h):
        for j in range(w):
            patch = np.tensordot(y[:, i, j], W, axes=1)    # (C_in, k, k)
            full[:, s*i : s*i + k, s*j : s*j + k] += patch
    # padding 是从输出上裁掉
    return full[:, pad : full.shape[1] - pad, pad : full.shape[2] - pad]

# ---------- PyTorch ----------
w = torch.randn(4, 3, 3, 3)
y = torch.randn(1, 4, 5, 5)
# (3, 9, 9)：式 (22)
ref = F.conv_transpose2d(y, w, stride=2, padding=1).numpy()[0]
# 输出：~1e-6
print(np.abs(conv_transpose2d(y.numpy()[0], w.numpy(), 2, 1) - ref).max())

# ---------- 棋盘格：全 1 输入、全 1 的 3×3 核、stride 2 ----------
out = conv_transpose2d(np.ones((1, 4, 4)), np.ones((1, 1, 3, 3)), s=2)
print(out[0, 2:7, 2:7])                  # 内部的值在 1、2、4 之间交替

# %% 11.1
# ---------- NumPy ----------
V, D = 10, 4
W = np.random.randn(V, D)                # 嵌入表：第 i 行就是 id = i 的向量
ids = np.array([3, 7, 3])
onehot = np.eye(V)[ids]                  # (3, V)
print(np.abs(W[ids] - onehot @ W).max()) # 0：查表 = one-hot 乘矩阵，式 (29)

# ---------- PyTorch ----------
emb = nn.Embedding(V, D)
emb.weight.data = torch.from_numpy(W)
# 输出：0
print(np.abs(emb(torch.from_numpy(ids)).detach().numpy() - W[ids]).max())

# %% 11.2
# ---------- NumPy ----------
# xs: (T, d_x)，W_ih: (d_h, d_x)，W_hh: (d_h, d_h)
def rnn_forward(xs, W_ih, W_hh, b_ih, b_hh):
    h = np.zeros(W_hh.shape[0])                  # h_0 = 0
    hs = []
    for x_t in xs:                               # 逐个时间步，必须串行
        # 式 (30)；PyTorch 有两个偏置，b = b_ih + b_hh
        h = np.tanh(W_ih @ x_t + b_ih + W_hh @ h + b_hh)
        hs.append(h)
    return np.stack(hs)                          # (T, d_h)：每一步的隐状态

# ---------- PyTorch ----------
rnn, seq = nn.RNN(4, 5, batch_first=True), torch.randn(1, 6, 4)
# out: (1, 6, 5) 每步隐状态，h_last: (1, 1, 5)
out, h_last = rnn(seq)
P = [p.detach().numpy() for p in
     (rnn.weight_ih_l0, rnn.weight_hh_l0, rnn.bias_ih_l0, rnn.bias_hh_l0)]
ours = rnn_forward(seq.numpy()[0], *P)
print(np.abs(ours - out.detach().numpy()[0]).max())   # ~1e-7

# %% 12.1
# ---------- 数据：三类二维螺旋，每类 100 个点 ----------
def make_spiral(n=100, K=3, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for k in range(K):
        r = np.linspace(0.05, 1, n)                                   # 半径
        # 角度 + 噪声
        t = np.linspace(4 * k, 4 * (k + 1), n) + 0.2 * rng.standard_normal(n)
        X.append(np.stack([r * np.sin(t), r * np.cos(t)], axis=1))
        y.append(np.full(n, k))
    return np.concatenate(X), np.concatenate(y)

X, y = make_spiral()                              # X: (300, 2)，y: (300,)
rng = np.random.default_rng(1)
H, lr, steps = 64, 0.5, 3000
# Kaiming 初始化：权重方差 2/d_in
init = [rng.standard_normal((2, H)) * np.sqrt(2 / 2), np.zeros(H),
        rng.standard_normal((H, 3)) * np.sqrt(2 / H), np.zeros(3)]

# ---------- NumPy：前向 → 损失 → 手写反向 → SGD 更新 ----------
W1, b1, W2, b2 = [a.copy() for a in init]
losses_np = []
for step in range(steps):
    h_pre = X @ W1 + b1                           # 前向
    h = np.maximum(0, h_pre)
    z = h @ W2 + b2
    p = softmax(z)
    losses_np.append(-np.log(p[np.arange(len(y)), y]).mean())   # 交叉熵
    # 反向（第 2.3.1 节的表）
    dz = p.copy(); dz[np.arange(len(y)), y] -= 1; dz /= len(y)
    dh_pre = (dz @ W2.T) * (h_pre > 0)
    grads = [X.T @ dh_pre, dh_pre.sum(0), h.T @ dz, dz.sum(0)]
    for param, g in zip((W1, b1, W2, b2), grads):
        # SGD：θ ← θ - η g，原地修改
        param -= lr * g
acc_np = (z.argmax(1) == y).mean()

# ---------- PyTorch：同样的初始值，同样的步骤，反向和更新交给框架 ----------
Xt, yt = torch.tensor(X), torch.tensor(y)
params = [torch.tensor(a, requires_grad=True) for a in init]
opt = torch.optim.SGD(params, lr=lr)
losses_pt = []
for step in range(steps):
    z_t = (Xt @ params[0] + params[1]).relu() @ params[2] + params[3]
    loss = F.cross_entropy(z_t, yt)
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses_pt.append(loss.item())
acc_pt = (z_t.argmax(1) == yt).float().mean().item()

# 输出：初始约 1.1（≈ ln 3），最后远小于初始值
print(losses_np[0], losses_np[-1], acc_np)
# 输出：两条损失曲线逐步相同
print(max(abs(a - b) for a, b in zip(losses_np, losses_pt)), acc_pt)
'''


def split_cells(text):
    parts = re.split(r"^# %% (\S+)\n", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip("\n") for i in range(1, len(parts), 2)}


def main():
    import torch
    torch.manual_seed(0)
    np.random.seed(0)
    cells = split_cells(CELLS)
    if len(sys.argv) > 1 and sys.argv[1] == "--dump":
        out = sys.argv[2]
        os.makedirs(out, exist_ok=True)
        for k, v in cells.items():
            with open(os.path.join(out, k + ".py"), "w") as f:
                f.write(v + "\n")
        return
    ns = {}
    for key, code in cells.items():
        print(f"===== {key}")
        exec(compile(code, f"<cell {key}>", "exec"), ns)
    overfit_figure(ns)


def overfit_figure(ns):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    xs = np.linspace(0, 1, 400)
    fig, ax = plt.subplots(figsize=(7.6, 3.4), dpi=150)
    ax.plot(xs, ns["f"](xs), color="#98a2b3", lw=2, label="true function sin(2πx)")
    for lam, c in [(0, "#e0662b"), (1e-6, "#2a6fdb"), (1, "#12b76a")]:
        ax.plot(xs, ns["feats"](xs) @ ns["fit"](lam), color=c, lw=1.8, label=f"degree 9, λ = {lam:g}")
    ax.scatter(ns["x_tr"], ns["y_tr"], color="#202124", zorder=5, s=22, label="10 training points")
    ax.set_ylim(-1.8, 1.8)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "overfit.png"))
    print("wrote", os.path.join(FIG, "overfit.png"))


if __name__ == "__main__":
    main()
