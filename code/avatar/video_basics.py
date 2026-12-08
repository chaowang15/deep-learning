"""Video diffusion basics: from image diffusion to video diffusion.

Companion script for the post "视频生成基础：从图像扩散到视频扩散" (video-diffusion-basics).
Runs on CPU in a few seconds (PyTorch / NumPy / Matplotlib only) and

1. checks the hand calculations in the post (optical-flow constraint, aperture problem,
   temporal redundancy, (2+1)D vs 3D conv parameters / FLOPs, factorized vs full attention cost,
   token counts of a per-frame VAE vs a 3D VAE);
2. defines a zero-initialized temporal attention block and an identity-initialized (2+1)D conv,
   and checks them with asserts (shape, identity at init, only mixing along time, inflation);
3. runs a toy flicker experiment on a synthetic moving-square video and saves
   assets/video-diffusion-basics/flicker_experiment.png (300 dpi, English labels).

    python code/avatar/video_basics.py
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "assets", "video-diffusion-basics")


# ---------------------------------------------------------------------------
# 1. hand calculations
# ---------------------------------------------------------------------------
def check_hand_calculations():
    # optical-flow constraint, 1D ramp I(x) = 2x moved right by 0.5 px
    Ix, It = 2.0, (2 * (5 - 0.5)) - 2 * 5          # I(x, t+1) - I(x, t) at x = 5
    assert math.isclose(-It / Ix, 0.5)

    # 2D plane I = 3x + y moved by (1, 2): one equation 3u + v = 5, normal flow (1.5, 0.5)
    g = np.array([3.0, 1.0]); It = -5.0
    for u, v in [(1, 2), (0, 5), (5 / 3, 0)]:
        assert math.isclose(g @ np.array([u, v]) + It, 0.0, abs_tol=1e-12)
    normal = -It * g / (g @ g)
    assert np.allclose(normal, [1.5, 0.5])

    # temporal redundancy: 8x8 frame, 2x2 square moving 1 px right
    f0 = np.zeros((8, 8)); f0[3:5, 2:4] = 1
    f1 = np.zeros((8, 8)); f1[3:5, 3:5] = 1
    changed = int((f0 != f1).sum())
    assert changed == 4 and math.isclose(changed / 64, 0.0625)
    warped = np.roll(f1, -1, axis=1)                 # I_{t+1}(x + u), u = 1
    assert np.array_equal(warped, f0)

    # (2+1)D vs 3D conv, C = 320, 3x3(x3) kernels, latent 16 x 64 x 64
    C = 320
    p2d, p3d, p1d = 9 * C * C, 27 * C * C, 3 * C * C
    assert (p2d, p3d, p1d, p2d + p1d) == (921_600, 2_764_800, 307_200, 1_228_800)
    pos = 16 * 64 * 64
    fl3d, fl21 = 2 * p3d * pos, 2 * (p2d + p1d) * pos
    print(f"[conv] params 2D {p2d:,}  3D {p3d:,}  (2+1)D {p2d + p1d:,}  temporal only {p1d:,}")
    print(f"[conv] FLOPs 3D {fl3d:.3e}  (2+1)D {fl21:.3e}  ratio {fl3d / fl21:.2f}")

    # factorized vs full attention, latent grid 21 x 30 x 52 (81 frames, 480x832, 4x8x8 VAE, 2x2 patch)
    T, S, D = 21, 30 * 52, 1536
    full = (T * S) ** 2
    fact = T * S ** 2 + S * T ** 2
    assert (T * S, full, fact) == (32_760, 1_073_217_600, 51_793_560)
    print(f"[attn] N={T * S:,}  full pairs {full:.4e}  factorized {fact:.4e}  ratio {full / fact:.2f}")
    print(f"[attn] FLOPs (4 N^2 D, D={D}) full {4 * full * D:.4e}  factorized {4 * fact * D:.4e}")

    # per-frame 2D VAE (8x8) vs 3D VAE (4x8x8), 81 frames 480x832, 2x2 patch
    tok2d = 81 * (480 // 16) * (832 // 16)
    tok3d = (1 + (81 - 1) // 4) * (480 // 16) * (832 // 16)
    assert (tok2d, tok3d) == (126_360, 32_760)
    print(f"[vae ] tokens per-frame VAE {tok2d:,}  3D VAE {tok3d:,}  "
          f"ratio {tok2d / tok3d:.2f}  attention ratio {(tok2d / tok3d) ** 2:.1f}")


# ---------------------------------------------------------------------------
# 2. modules (same code as in the post)
# ---------------------------------------------------------------------------
def sincos(n, dim):
    # 正余弦位置编码：第 t 行是第 t 帧的时间位置向量，shape (n, dim)
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, dim, 2).float() / dim)
    pe = torch.zeros(n, dim)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return pe


class TemporalAttention(nn.Module):
    """沿时间轴的自注意力：每个空间位置 (h, w) 只在自己的 T 帧之间交换信息。"""

    def __init__(self, C, heads=4, max_T=64):
        super().__init__()
        assert C % heads == 0
        self.h, self.dh = heads, C // heads
        self.norm = nn.LayerNorm(C)
        self.qkv = nn.Linear(C, 3 * C)
        self.proj = nn.Linear(C, C)
        # 输出投影全零：分支输出恒为 0，整个块在初始化时就是恒等映射
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        # 注意力本身对顺序不敏感，必须加时间位置编码才知道哪帧在前
        self.register_buffer("pos", sincos(max_T, C), persistent=False)

    def forward(self, x):                                  # x: (B, C, T, H, W)
        B, C, T, H, W = x.shape
        # (B,C,T,H,W) -> (B,H,W,T,C) -> (B*H*W, T, C)：空间位置并进 batch，序列轴是时间
        s = x.permute(0, 3, 4, 2, 1).reshape(B * H * W, T, C)
        a = self.norm(s) + self.pos[:T]                     # 位置编码只进注意力分支
        q, k, v = (self.qkv(a)
                   .reshape(B * H * W, T, 3, self.h, self.dh)
                   .permute(2, 0, 3, 1, 4))                 # 3 个 (B*H*W, h, T, dh)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)  # (B*H*W, h, T, T)
        o = att.softmax(dim=-1) @ v                         # (B*H*W, h, T, dh)
        o = o.transpose(1, 2).reshape(B * H * W, T, C)      # 拼回多头
        s = s + self.proj(o)                                # 残差：初始化时 proj(o) = 0
        # (B*H*W, T, C) -> (B,H,W,T,C) -> (B,C,T,H,W)
        return s.reshape(B, H, W, T, C).permute(0, 4, 3, 1, 2)


class Conv2Plus1D(nn.Module):
    """(2+1)D 卷积：先逐帧 2D 卷积（可直接用预训练权重），再逐位置 1D 时间卷积。"""

    def __init__(self, conv2d: nn.Conv2d, kt=3):
        super().__init__()
        self.spatial = conv2d
        C = conv2d.out_channels
        self.temporal = nn.Conv1d(C, C, kt, padding=kt // 2)
        # 时间卷积初始化为恒等：只有中心抽头是单位矩阵，其余抽头和偏置为 0
        with torch.no_grad():
            self.temporal.weight.zero_()
            self.temporal.weight[:, :, kt // 2] = torch.eye(C)
            self.temporal.bias.zero_()

    def forward(self, x):                                  # x: (B, C, T, H, W)
        B, C, T, H, W = x.shape
        # 帧并进 batch，做普通 2D 卷积
        y = self.spatial(x.transpose(1, 2).reshape(B * T, C, H, W))
        C2, H2, W2 = y.shape[1:]
        # (B*T,C2,H2,W2) -> (B,H2,W2,C2,T) -> (B*H2*W2, C2, T)：空间位置并进 batch，沿时间做 1D 卷积
        y = y.reshape(B, T, C2, H2, W2).permute(0, 3, 4, 2, 1).reshape(B * H2 * W2, C2, T)
        y = self.temporal(y)
        return y.reshape(B, H2, W2, C2, T).permute(0, 3, 4, 1, 2)   # (B, C2, T, H2, W2)


def inflate_conv2d(conv2d: nn.Conv2d, kt=3):
    """I3D 式膨胀：2D 核沿时间复制 kt 份再除以 kt，静止视频上输出与 2D 卷积相同。"""
    k = conv2d.kernel_size[0]
    conv3d = nn.Conv3d(conv2d.in_channels, conv2d.out_channels, (kt, k, k),
                       padding=(kt // 2, k // 2, k // 2))
    with torch.no_grad():
        conv3d.weight.copy_(conv2d.weight.unsqueeze(2).repeat(1, 1, kt, 1, 1) / kt)
        conv3d.bias.copy_(conv2d.bias)
    return conv3d


def check_modules():
    torch.manual_seed(0)
    B, C, T, H, W = 2, 32, 8, 5, 6
    x = torch.randn(B, C, T, H, W)

    blk = TemporalAttention(C, heads=4)
    y = blk(x)
    assert y.shape == x.shape                               # (1) shape 不变
    assert torch.equal(y, x)                                # (2) 初始化时严格恒等

    with torch.no_grad():                                   # 随机化输出投影，模拟训练后的状态
        nn.init.normal_(blk.proj.weight, std=0.2)
    x2 = x.clone()
    x2[:, :, 3, 2, 4] += 1.0                                # 只改第 3 帧、位置 (2, 4)
    d = (blk(x2) - blk(x)).abs().sum(dim=(0, 1))            # (T, H, W)
    mask = torch.zeros(H, W, dtype=torch.bool); mask[2, 4] = True
    assert d[:, ~mask].max() == 0                           # (3) 其他空间位置完全不受影响
    assert (d[:, mask].squeeze(-1) > 0).all()               # (4) 同一位置的所有帧都被影响

    # (2+1)D：时间卷积恒等初始化时，等于逐帧做原来的 2D 卷积
    conv = nn.Conv2d(C, C, 3, padding=1)
    c21 = Conv2Plus1D(conv)
    ref = conv(x.transpose(1, 2).reshape(B * T, C, H, W)).reshape(B, T, C, H, W).transpose(1, 2)
    assert torch.allclose(c21(x), ref, atol=1e-6)

    # 参数量与第 4.5 节手算一致（不计偏置）
    big = nn.Conv2d(320, 320, 3, padding=1, bias=False)
    assert big.weight.numel() == 921_600
    assert nn.Conv3d(320, 320, 3, bias=False).weight.numel() == 2_764_800
    assert nn.Conv1d(320, 320, 3, bias=False).weight.numel() == 307_200

    # I3D 膨胀：静止视频（每帧相同）上，内部帧的输出与 2D 卷积逐元素相同
    frame = torch.randn(B, C, H, W)
    static = frame[:, :, None].repeat(1, 1, T, 1, 1)
    out3d = inflate_conv2d(conv)(static)
    assert torch.allclose(out3d[:, :, 1:-1], conv(frame)[:, :, None].expand_as(out3d[:, :, 1:-1]),
                          atol=1e-5)
    print("[code] all module asserts passed")


# ---------------------------------------------------------------------------
# 3. toy flicker experiment
# ---------------------------------------------------------------------------
T_, S_, SQ, SPEED, Y0, X0 = 32, 64, 24, 1, 20, 4      # frames, size, square side, px/frame, top-left


def make_video():
    """Static smooth background + a textured square moving SPEED px/frame to the right."""
    yy, xx = np.mgrid[0:S_, 0:S_] / S_
    bg = 0.35 + 0.15 * np.sin(2 * np.pi * xx * 1.5) * np.cos(2 * np.pi * yy)
    tex = 0.75 + 0.15 * ((np.arange(SQ)[:, None] // 3 + np.arange(SQ)[None] // 3) % 2)
    vid = np.repeat(bg[None], T_, axis=0)
    inside = np.zeros((T_, S_, S_), dtype=bool)
    for t in range(T_):
        x0 = X0 + SPEED * t
        vid[t, Y0:Y0 + SQ, x0:x0 + SQ] = tex
        inside[t, Y0:Y0 + SQ, x0:x0 + SQ] = True
    return vid, inside


def warp_back(nxt, inside_t):
    """Backward-warp frame t+1 to frame t with the true flow: pixels of the square at t move by SPEED."""
    out = nxt.copy()                                    # background flow = 0
    ys, xs = np.nonzero(inside_t)
    out[ys, xs] = nxt[ys, xs + SPEED]
    return out


def valid_mask(inside_t, inside_n):
    """Pixels of frame t visible in frame t+1: exclude background that gets covered by the square."""
    return ~(~inside_t & inside_n)


def make_noise(rng, inside, rho, sigma, follow_flow):
    n = np.empty((T_, S_, S_))
    n[0] = sigma * rng.standard_normal((S_, S_))
    for t in range(1, T_):
        prev = n[t - 1].copy()
        if follow_flow:                                 # transport the noise with the content
            moved = prev.copy()
            ys, xs = np.nonzero(inside[t - 1])
            moved[inside[t]] = 0.0
            moved[ys, xs + SPEED] = prev[ys, xs]
            fresh = inside[t - 1] & ~inside[t]          # disoccluded background: no history
            moved[fresh] = sigma * rng.standard_normal(fresh.sum())
            prev = moved
        n[t] = rho * prev + math.sqrt(1 - rho ** 2) * sigma * rng.standard_normal((S_, S_))
    return n


def flicker_metrics(vid, inside):
    raw, warped = [], []
    for t in range(T_ - 1):
        raw.append(np.mean((vid[t + 1] - vid[t]) ** 2))
        m = valid_mask(inside[t], inside[t + 1])
        warped.append(np.mean((warp_back(vid[t + 1], inside[t]) - vid[t])[m] ** 2))
    return float(np.mean(raw)), float(np.mean(warped))


def run_experiment():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    vid, inside = make_video()
    sigma = 0.1

    cr, cw = flicker_metrics(vid, inside)
    assert cw < 1e-20                                   # clean video: warped error is exactly 0
    frac_sq = np.mean([inside[t][valid_mask(inside[t], inside[t + 1])].mean() for t in range(T_ - 1)])

    rhos = np.array([0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0])
    screen, flow = [], []
    for r in rhos:
        screen.append(flicker_metrics(vid + make_noise(rng, inside, r, sigma, False), inside)[1])
        flow.append(flicker_metrics(vid + make_noise(rng, inside, r, sigma, True), inside)[1])
    screen, flow = np.array(screen), np.array(flow)
    theory_flow = 2 * sigma ** 2 * (1 - rhos)
    theory_screen = (1 - frac_sq) * theory_flow + frac_sq * 2 * sigma ** 2

    cases = {
        "independent": vid + make_noise(rng, inside, 0.0, sigma, False),
        "screen-space\nrho=0.9": vid + make_noise(rng, inside, 0.9, sigma, False),
        "flow-aligned\nrho=0.9": vid + make_noise(rng, inside, 0.9, sigma, True),
    }
    bars = {"clean": (cr, cw)}
    bars.update({k: flicker_metrics(v, inside) for k, v in cases.items()})

    print(f"[exp ] square fraction of valid pixels {frac_sq:.3f}, 2 sigma^2 = {2 * sigma ** 2:.4f}")
    for r, s, f in zip(rhos, screen, flow):
        print(f"[exp ] rho={r:.2f}  warped MSE screen-space {s:.5f}  flow-aligned {f:.5f}  "
              f"theory flow {2 * sigma ** 2 * (1 - r):.5f}")
    for k, (r, w) in bars.items():
        print(f"[exp ] {k.replace(chr(10), ' '):24s} raw adjacent MSE {r:.5f}  warped MSE {w:.5f}")

    # ---- figure ----
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(10, 6.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], width_ratios=[1, 1, 1.15],
                          hspace=0.55, wspace=0.32)
    row = Y0 + SQ // 2
    for i, (name, v) in enumerate(cases.items()):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(v[:, row, :], cmap="gray", vmin=0.0, vmax=1.1, aspect="auto",
                  interpolation="nearest")
        ax.set_title(name.replace("\n", ", "))
        ax.set_xlabel("x (pixel)")
        if i == 0:
            ax.set_ylabel("frame t")
    ax = fig.add_subplot(gs[1, :2])
    ax.plot(rhos, screen, "o-", color="#b5651d", label="screen-space correlated noise")
    ax.plot(rhos, flow, "s-", color="#2f5d8a", label="flow-aligned correlated noise")
    ax.plot(rhos, theory_screen, "--", color="#b5651d", lw=1, alpha=0.8, label="theory (screen-space)")
    ax.plot(rhos, theory_flow, "--", color="#2f5d8a", lw=1, alpha=0.8, label=r"theory $2\sigma^2(1-\rho)$")
    ax.set_xlabel(r"temporal correlation $\rho$ of the noise")
    ax.set_ylabel("flow-warped MSE")
    ax.set_title(r"Flicker vs temporal correlation ($\sigma$ = 0.1 per frame)")
    ax.set_ylim(bottom=-0.001)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax = fig.add_subplot(gs[1, 2])
    names = list(bars)
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, [bars[k][0] for k in names], 0.4, color="#e6eef6", edgecolor="#2f5d8a",
           label="raw adjacent-frame MSE")
    ax.bar(xs + 0.2, [bars[k][1] for k in names], 0.4, color="#f8ece0", edgecolor="#b5651d",
           label="flow-warped MSE")
    short = {"clean": "clean", "independent": "indep.", "screen-space\nrho=0.9": "screen\nrho=0.9",
             "flow-aligned\nrho=0.9": "flow\nrho=0.9"}
    ax.set_xticks(xs)
    ax.set_xticklabels([short[k] for k in names], fontsize=7.5)
    ax.set_title("Raw vs flow-warped difference")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    ax.set_ylim(0, max(max(b) for b in bars.values()) * 1.35)
    path = os.path.join(OUT, "flicker_experiment.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[exp ] saved {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    check_hand_calculations()
    check_modules()
    run_experiment()
