"""Video foundation-model backbone from scratch (Wan 2.1 / Movie Gen style), CPU, a few seconds.

Modules: CausalConv3d (with streaming cache), StreamingCausalVAE3D (1+4k frames -> 1+k latents),
3D patchify, RoPE3D (d_t/d_h/d_w split), VideoDiTBlock (adaLN-Zero + QK-Norm + 3D attention + SwiGLU),
MiniVideoDiT with a Flow Matching loss / Euler sampler.   Run: python video_backbone.py
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


# ---------------------------------------------------------------- 1. CausalConv3d
class CausalConv3d(nn.Module):
    """Conv3d: time padded only on the left (k_t-1 frames), space padded symmetrically.
    stream=True keeps the last k_t-1 input frames in self.cache instead of zero padding."""

    def __init__(self, cin, cout, k=(3, 3, 3), stride=(1, 1, 1)):
        super().__init__()
        assert stride[0] == 1, "temporal stride is handled outside (see Down)"
        self.kt = k[0]
        self.sp_pad = (k[2] // 2, k[2] // 2, k[1] // 2, k[1] // 2)  # (W_l, W_r, H_l, H_r)
        self.conv = nn.Conv3d(cin, cout, k, stride=stride)
        self.cache = None

    def reset(self):
        self.cache = None

    def forward(self, x, stream=False, first=True):  # x: (B, C, T, H, W)
        if self.kt > 1:
            if stream:
                if self.cache is None:  # start of stream == zero left padding
                    self.cache = x.new_zeros(x.shape[0], x.shape[1], self.kt - 1, *x.shape[3:])
                x = torch.cat([self.cache, x], dim=2)  # (B, C, k_t-1+T, H, W)
                self.cache = x[:, :, -(self.kt - 1):]  # keep the newest k_t-1 frames
            else:
                x = F.pad(x, (0, 0, 0, 0, self.kt - 1, 0))  # left-only in time
        return self.conv(F.pad(x, self.sp_pad))


# ---------------------------------------------------------------- 2. Causal 3D VAE
class ChannelRMSNorm(nn.Module):
    """Normalise over channels only, so no statistic ever mixes different frames (GroupNorm would)."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.g, self.eps = nn.Parameter(torch.ones(1, c, 1, 1, 1)), eps

    def forward(self, x, stream=False, first=True):
        return x * torch.rsqrt(x.pow(2).mean(1, keepdim=True) + self.eps) * self.g


class ResBlock3d(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n1, self.c1 = ChannelRMSNorm(cin), CausalConv3d(cin, cout)
        self.n2, self.c2 = ChannelRMSNorm(cout), CausalConv3d(cout, cout)
        self.skip = CausalConv3d(cin, cout, (1, 1, 1)) if cin != cout else nn.Identity()

    def forward(self, x, stream=False, first=True):
        h = self.c1(F.silu(self.n1(x)), stream)
        h = self.c2(F.silu(self.n2(h)), stream)
        return h + (self.skip(x, stream) if isinstance(self.skip, CausalConv3d) else x)


class Down(nn.Module):
    """Spatial 2x (stride-2 conv); optionally temporal 2x on 1+2m frames -> 1+m frames:
    first frame is kept alone (duplicated to fill the 2C input), the rest are merged in pairs."""

    def __init__(self, cin, cout, time):
        super().__init__()
        self.time = time
        if time:
            self.tmix = nn.Conv3d(2 * cin, cin, 1)
        self.sp = CausalConv3d(cin, cout, (1, 3, 3), stride=(1, 2, 2))

    def forward(self, x, stream=False, first=True):
        if self.time:
            B, C, T, H, W = x.shape
            assert (T - 1) % 2 == 0
            head = self.tmix(torch.cat([x[:, :, :1]] * 2, dim=1))  # (B, C, 1, H, W)
            rest = x[:, :, 1:].reshape(B, C, (T - 1) // 2, 2, H, W)  # pair up frames
            rest = rest.permute(0, 1, 3, 2, 4, 5).reshape(B, 2 * C, (T - 1) // 2, H, W)
            x = torch.cat([head, self.tmix(rest)], dim=2)  # (B, C, 1+(T-1)/2, H, W)
        return self.sp(x)


class Up(nn.Module):
    """Optional temporal 2x (causal conv -> 2C channels -> 2 frames) then spatial 2x.
    The first frame of the *whole video* is not doubled (first=True); later chunks always are."""

    def __init__(self, cin, cout, time):
        super().__init__()
        self.time = time
        if time:
            self.tconv = CausalConv3d(cin, 2 * cin, (3, 1, 1))
        self.sp = CausalConv3d(cin, cout, (1, 3, 3))

    def forward(self, x, stream=False, first=True):
        if self.time:
            y = self.tconv(x, stream)  # (B, 2C, T, H, W)
            B, C2, T, H, W = y.shape
            C = C2 // 2
            head = y[:, :C, :1] if first else None
            rest = y[:, :, 1:] if first else y
            Tr = rest.shape[2]
            rest = rest.reshape(B, 2, C, Tr, H, W).permute(0, 2, 3, 1, 4, 5).reshape(B, C, 2 * Tr, H, W)
            x = rest if head is None else torch.cat([head, rest], dim=2)
        x = F.interpolate(x, scale_factor=(1, 2, 2), mode="nearest")
        return self.sp(x)


class Head(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n, self.c = ChannelRMSNorm(cin), CausalConv3d(cin, cout)

    def forward(self, x, stream=False, first=True):
        return self.c(F.silu(self.n(x)), stream)


class StreamingCausalVAE3D(nn.Module):
    """(B,3,1+4k,H,W) <-> (B,zc,1+k,H/8,W/8). Time 4x = two temporal 2x stages, space 8x = three."""

    def __init__(self, zc=8, ch=(16, 32, 64)):
        super().__init__()
        c0, c1, c2 = ch
        self.enc = nn.ModuleList([
            CausalConv3d(3, c0), ResBlock3d(c0, c0), Down(c0, c1, time=False),
            ResBlock3d(c1, c1), Down(c1, c2, time=True), ResBlock3d(c2, c2),
            Down(c2, c2, time=True), ResBlock3d(c2, c2), Head(c2, 2 * zc)])
        self.dec = nn.ModuleList([
            CausalConv3d(zc, c2), ResBlock3d(c2, c2), Up(c2, c2, time=True),
            ResBlock3d(c2, c1), Up(c1, c1, time=True), ResBlock3d(c1, c0),
            Up(c0, c0, time=False), ResBlock3d(c0, c0), Head(c0, 3)])

    def reset(self):
        for m in self.modules():
            if isinstance(m, CausalConv3d):
                m.reset()

    def encode(self, x):  # x: (B,3,1+4k,H,W) -> mean, logvar: (B,zc,1+k,H/8,W/8)
        assert (x.shape[2] - 1) % 4 == 0
        for m in self.enc:
            x = m(x)
        return x.chunk(2, dim=1)

    def decode(self, z, stream=False, first=True):  # z: (B,zc,T_lat,h,w)
        for m in self.dec:
            z = m(z, stream, first)
        return z  # (B,3, 1+4(T_lat-1) if first else 4*T_lat, H, W)

    @torch.no_grad()
    def decode_stream(self, z_chunks):
        """Feed latent chunks one by one; yields pixel chunks. Chunk 0 may have any length >=1."""
        self.reset()
        for i, zc in enumerate(z_chunks):
            yield self.decode(zc, stream=True, first=(i == 0))


# ---------------------------------------------------------------- 3. Patchify + RoPE3D
def patchify3d(x, p=(1, 2, 2)):  # (B,C,T,H,W) -> (B,N,C*pt*ph*pw), N=(T/pt)(H/ph)(W/pw)
    B, C, T, H, W = x.shape
    pt, ph, pw = p
    x = x.reshape(B, C, T // pt, pt, H // ph, ph, W // pw, pw)
    return x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(B, -1, C * pt * ph * pw)


def unpatchify3d(x, grid, C, p=(1, 2, 2)):  # (B,N,C*pt*ph*pw) -> (B,C,T,H,W)
    (Tg, Hg, Wg), (pt, ph, pw) = grid, p
    x = x.reshape(x.shape[0], Tg, Hg, Wg, C, pt, ph, pw)
    return x.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(x.shape[0], C, Tg * pt, Hg * ph, Wg * pw)


def grid_pos(T, H, W):  # (N,3) integer (t,h,w) coordinates, t-major, same order as patchify3d
    g = torch.stack(torch.meshgrid(torch.arange(T), torch.arange(H), torch.arange(W), indexing="ij"), -1)
    return g.reshape(-1, 3).float()


class RoPE3D(nn.Module):
    """Split d_head into d_t + d_h + d_w (Wan 2.1, d_head=128: 44/42/42); rotate pairs inside each
    segment by (coordinate * theta^(-2i/d_axis))."""

    def __init__(self, d_head, theta=10000.0):
        super().__init__()
        self.d_h = self.d_w = 2 * (d_head // 6)
        self.d_t = d_head - self.d_h - self.d_w
        for name, d in (("t", self.d_t), ("h", self.d_h), ("w", self.d_w)):
            self.register_buffer(f"inv_{name}", 1.0 / theta ** (torch.arange(0, d, 2).double() / d), persistent=False)

    def angles(self, pos):  # pos (N,3) -> (N, d_head/2)
        p = pos.double()
        return torch.cat([p[:, :1] * self.inv_t, p[:, 1:2] * self.inv_h, p[:, 2:] * self.inv_w], -1)

    def forward(self, x, pos):  # x (B,heads,N,d_head), pos (N,3)
        ang = self.angles(pos)
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)  # (N, d/2)
        x1, x2 = x[..., 0::2], x[..., 1::2]  # (B,heads,N,d/2) each
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


# ---------------------------------------------------------------- 4. VideoDiTBlock + MiniVideoDiT
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class VideoDiTBlock(nn.Module):
    def __init__(self, dim, heads, rope, mlp_ratio=8 / 3):
        super().__init__()
        self.h, self.dh, self.rope = heads, dim // heads, rope
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)  # QK-Norm, per head
        hid = int(dim * mlp_ratio)
        self.w1, self.w3, self.w2 = nn.Linear(dim, hid), nn.Linear(dim, hid), nn.Linear(hid, dim)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))  # shift/scale/gate x 2
        nn.init.zeros_(self.mod[1].weight), nn.init.zeros_(self.mod[1].bias)  # adaLN-Zero

    def forward(self, x, c, pos):  # x (B,N,D), c (B,D), pos (N,3)
        B, N, D = x.shape
        s1, c1, g1, s2, c2, g2 = [m[:, None] for m in self.mod(c).chunk(6, -1)]  # (B,1,D)
        h = self.n1(x) * (1 + c1) + s1
        q, k, v = self.qkv(h).reshape(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)  # (B,h,N,dh)
        q, k = self.rope(self.qn(q), pos), self.rope(self.kn(k), pos)
        o = F.scaled_dot_product_attention(q, k, v)  # full 3D attention, no mask
        x = x + g1 * self.proj(o.transpose(1, 2).reshape(B, N, D))
        h = self.n2(x) * (1 + c2) + s2
        return x + g2 * self.w2(F.silu(self.w1(h)) * self.w3(h))  # SwiGLU


def timestep_embedding(t, dim, max_period=10000.0):  # t (B,) -> (B,dim)
    half = dim // 2
    f = torch.exp(-torch.log(torch.tensor(max_period)) * torch.arange(half) / half)
    a = t[:, None].float() * f[None]
    return torch.cat([a.cos(), a.sin()], -1)


class MiniVideoDiT(nn.Module):
    def __init__(self, in_ch=8, dim=128, depth=2, heads=4, patch=(1, 2, 2)):
        super().__init__()
        self.in_ch, self.patch, self.dim = in_ch, patch, dim
        self.embed = nn.Linear(in_ch * patch[0] * patch[1] * patch[2], dim)
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.rope = RoPE3D(dim // heads)
        self.blocks = nn.ModuleList([VideoDiTBlock(dim, heads, self.rope) for _ in range(depth)])
        self.fn = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.fmod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out = nn.Linear(dim, in_ch * patch[0] * patch[1] * patch[2])
        for l in (self.fmod[1], self.out):
            nn.init.zeros_(l.weight), nn.init.zeros_(l.bias)

    def forward(self, x, t):  # x (B,C,T,H,W) latent, t (B,) in [0,1]
        B, C, T, H, W = x.shape
        grid = (T // self.patch[0], H // self.patch[1], W // self.patch[2])
        pos = grid_pos(*grid)  # (N,3)
        h = self.embed(patchify3d(x, self.patch))  # (B,N,D)
        c = self.t_mlp(timestep_embedding(t * 1000, self.dim))  # (B,D)
        for blk in self.blocks:
            h = blk(h, c, pos)
        s, sc = self.fmod(c).chunk(2, -1)
        h = self.out(self.fn(h) * (1 + sc[:, None]) + s[:, None])  # (B,N,C*p)
        return unpatchify3d(h, grid, C, self.patch)  # (B,C,T,H,W)


def flow_matching_loss(model, x0):  # t=0 data, t=1 noise: x_t=(1-t)x0+t*eps, target v=eps-x0
    t = torch.rand(x0.shape[0])
    eps = torch.randn_like(x0)
    xt = (1 - t.view(-1, 1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1, 1) * eps
    return F.mse_loss(model(xt, t), eps - x0)


@torch.no_grad()
def sample(model, shape, steps=8):  # Euler from t=1 (noise) to t=0 (data)
    x = torch.randn(shape)
    for i in range(steps):
        t = torch.full((shape[0],), 1 - i / steps)
        x = x - model(x, t) / steps
    return x


# ---------------------------------------------------------------- tests
def test_causal_conv():
    conv = CausalConv3d(3, 5, (3, 3, 3)).double()
    x = torch.randn(2, 3, 11, 6, 6).double()
    full = conv(x)
    outs = [conv(c, stream=True) for c in x.split([1, 3, 2, 4, 1], dim=2)]  # uneven chunks
    err = (full - torch.cat(outs, 2)).abs().max().item()
    assert torch.allclose(full, torch.cat(outs, 2), atol=1e-5), err
    x2 = x.clone()
    x2[:, :, 7:] += 1.0  # change the future
    assert torch.equal(conv(x2)[:, :, :7], full[:, :, :7])  # past outputs untouched
    plain = nn.Conv3d(3, 5, 3, padding=1).double()
    assert not torch.allclose(plain(x2)[:, :, :7], plain(x)[:, :, :7])  # plain Conv3d peeks at future
    print(f"[1] CausalConv3d full vs streamed max err = {err:.2e}  (past unaffected by future: OK)")


def test_vae():
    vae = StreamingCausalVAE3D().eval()
    k = 3
    x = torch.randn(1, 3, 1 + 4 * k, 32, 32)
    with torch.no_grad():
        z, _ = vae.encode(x)
        assert z.shape == (1, 8, 1 + k, 4, 4), z.shape  # 1+4k -> 1+k, 8x spatial
        full = vae.decode(z)
        assert full.shape == x.shape, full.shape
        x2 = x.clone()
        x2[:, :, -4:] += 1.0
        z2, _ = vae.encode(x2)
        assert torch.equal(z2[:, :, :k], z[:, :, :k]) and not torch.equal(z2[:, :, k:], z[:, :, k:])
        pieces = list(vae.decode_stream(z.split([2, 1, 1], dim=2)))  # 1+1 latent, then 1, then 1
    assert [p.shape[2] for p in pieces] == [5, 4, 4]
    err = (full - torch.cat(pieces, 2)).abs().max().item()
    assert torch.allclose(full, torch.cat(pieces, 2), atol=1e-5), err
    print(f"[2] VAE {tuple(x.shape)} -> {tuple(z.shape)} -> {tuple(full.shape)}; chunks {[p.shape[2] for p in pieces]}; "
          f"stream-vs-full max err = {err:.2e}")


def test_rope3d():
    rope = RoPE3D(128)
    assert (rope.d_t, rope.d_h, rope.d_w) == (44, 42, 42)
    q, k = torch.randn(1, 1, 1, 128).double(), torch.randn(1, 1, 1, 128).double()
    P = lambda p: torch.tensor([p], dtype=torch.float64)
    dot = lambda pq, pk: (rope(q, P(pq)) * rope(k, P(pk))).sum().item()
    base = dot([2.0, 3.0, 5.0], [4.0, 7.0, 1.0])  # delta = (2, 4, -4)
    worst = 0.0
    for _ in range(20):
        s = torch.randn(3).mul(30).tolist()  # arbitrary shift, even non-integer
        a = [2.0 + s[0], 3.0 + s[1], 5.0 + s[2]]
        b = [4.0 + s[0], 7.0 + s[1], 1.0 + s[2]]
        worst = max(worst, abs(dot(a, b) - base))
    assert worst < 1e-8, worst
    assert abs(dot([0, 0, 0], [1, 0, 0]) - dot([0, 0, 0], [0, 1, 0])) > 1e-6  # axes are distinct
    print(f"[3] RoPE3D split {rope.d_t}/{rope.d_h}/{rope.d_w}; relative-shift invariance max dev = {worst:.2e}")


def test_dit():
    xi = torch.arange(1 * 1 * 3 * 4 * 6).float().reshape(1, 1, 3, 4, 6)  # patchify round trip + token order
    tok = patchify3d(xi)
    assert torch.equal(unpatchify3d(tok, (3, 2, 3), 1), xi)
    pos = grid_pos(3, 2, 3)
    for n in (0, 7, 17):
        t_, h_, w_ = [int(v) for v in pos[n]]
        assert tok[0, n, 0] == xi[0, 0, t_, 2 * h_, 2 * w_]
    model = MiniVideoDiT()
    x0 = torch.randn(2, 8, 4, 8, 8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = None
    for step in range(40):
        loss = flow_matching_loss(model, x0)
        opt.zero_grad(), loss.backward()
        if step == 5:  # after zero-init gates opened up every parameter must get a gradient
            for n, p in model.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), n
            assert all(p.grad.abs().sum() > 0 for p in model.blocks[0].qkv.parameters())
        opt.step()
        first = first or loss.item()
    y = model(x0, torch.rand(2))
    assert y.shape == x0.shape
    xs = sample(model, (1, 8, 4, 8, 8))
    assert xs.shape == (1, 8, 4, 8, 8) and torch.isfinite(xs).all()
    print(f"[4] MiniVideoDiT params={sum(p.numel() for p in model.parameters())/1e6:.2f}M, "
          f"FM loss {first:.3f} -> {loss.item():.3f}, grads finite, sample {tuple(xs.shape)}")


def make_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = 8
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for a, (name, conv) in zip(ax[0], [("Plain Conv3d (k_t=3, pad=1)", nn.Conv3d(1, 1, (3, 1, 1), padding=(1, 0, 0))),
                                       ("CausalConv3d (k_t=3, left pad 2)", CausalConv3d(1, 1, (3, 1, 1)))]):
        x = torch.randn(1, 1, T, 1, 1, requires_grad=True)
        M = torch.zeros(T, T)
        y = conv(x)
        for o in range(T):
            g, = torch.autograd.grad(y[0, 0, o, 0, 0], x, retain_graph=True)
            M[o] = (g[0, 0, :, 0, 0].abs() > 0).float()
        a.imshow(M, cmap="Blues", vmin=0, vmax=1.3)
        a.set_title(name), a.set_xlabel("input frame"), a.set_ylabel("output frame")
    rope = RoPE3D(128).double()
    q = torch.ones(1, 1, 1, 128).double()
    delta = torch.arange(0, 41).double()
    for axis, label, colr in ((0, "time (44 dims)", "C3"), (1, "height (42 dims)", "C0"), (2, "width (42 dims)", "C2")):
        pos = torch.zeros(len(delta), 3).double()
        pos[:, axis] = delta
        k = rope(q.expand(1, 1, len(delta), 128).clone(), pos)
        q0 = rope(q, torch.zeros(1, 3).double())
        ax[1, 0].plot(delta, (q0 * k).sum(-1).flatten() / 128, label=label, color=colr)
    ax[1, 0].set_title("RoPE3D: q.k vs offset on each axis (q=k=1)")
    ax[1, 0].set_xlabel("relative offset (frames / tokens)"), ax[1, 0].set_ylabel("normalized logit"), ax[1, 0].legend()
    for axis, label, colr in ((0, "t", "C3"), (1, "h", "C0")):
        d = (rope.d_t, rope.d_h)[axis]
        inv = (rope.inv_t, rope.inv_h)[axis]
        ax[1, 1].semilogy(torch.arange(len(inv)), inv, "o-", label=f"{label}-axis freqs ({d} dims)", color=colr)
    ax[1, 1].set_title("RoPE3D frequency tables (theta=10000)")
    ax[1, 1].set_xlabel("pair index i"), ax[1, 1].set_ylabel("rad per unit"), ax[1, 1].legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=130)
    print(f"[5] figure saved to {path}")


if __name__ == "__main__":
    test_causal_conv()
    test_vae()
    test_rope3d()
    test_dit()
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    make_figure(os.path.join(root, "assets", "video-dit-vae", "causal_conv_and_rope3d.png"))
    print("all video backbone checks passed")
