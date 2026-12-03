"""Mini streaming audio-driven avatar DiT, from scratch (CPU, a few seconds).

One self-contained file that contains, module by module:
  RollingRoPE3D / block_causal_mask      -- 3D RoPE on Pre-RoPE K, block-causal (+sink, +window) mask
  RollingKVCache                         -- sink (never evicted) + ring buffer of the last W blocks
  BlockCausalSelfAttention               -- Pre-RoPE cache, window-relative time remap
  TemporalLocalAudioCrossAttention       -- frame f only sees audio features [(f-lb)*AF, (f+1+la)*AF)
  MiniStreamingAvatarDiT + generate_stream (2-4 step flow matching, history_corrupt switch)
  dmd_train_step                         -- Self-Forcing rollout + DMD proxy loss + fake-score update
Everything below the line "# ===== tests" is verification and plotting, not part of the model.

Run:  python code/avatar/mini_streaming_avatar.py
      -> assets/streaming-avatar-from-scratch/block_causal_masks.png
"""
import copy
import math
import os
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Cfg:
    C: int = 4           # latent channels
    h: int = 2           # latent height (tokens)
    w: int = 2           # latent width  (tokens)  -> S = h*w = 4 tokens per latent frame
    d: int = 64          # model width
    H: int = 4           # heads -> head_dim = 16
    L: int = 2           # layers
    B: int = 2           # latent frames per block
    W: int = 3           # history window, in blocks
    Da: int = 32         # audio feature dim
    AF: int = 8          # audio feature frames (50 Hz) per latent frame (6.25 Hz)
    lb: int = 1          # audio look-back, in latent frames
    la: int = 1          # audio look-ahead, in latent frames

    @property
    def S(self): return self.h * self.w        # tokens per latent frame
    @property
    def hd(self): return self.d // self.H      # head dim
    @property
    def T(self): return self.B * self.S        # tokens per block


def grid_pos(t0, nf, h, w):
    """(t,h,w) integer coordinates of nf frames starting at time t0 -> [nf*h*w, 3]"""
    t = torch.arange(t0, t0 + nf).view(nf, 1, 1).expand(nf, h, w)
    y = torch.arange(h).view(1, h, 1).expand(nf, h, w)
    x = torch.arange(w).view(1, 1, w).expand(nf, h, w)
    return torch.stack([t, y, x], -1).reshape(-1, 3)


# ---------------------------------------------------------------- module 2: RoPE, masks, attention
class RollingRoPE3D:
    """Rotate head_dim split as (time, height, width) = (hd/2, hd/4, hd/4). Applied at USE time, to Pre-RoPE q/k."""
    def __init__(self, hd, base=10000.0):
        self.dims = (hd // 2, hd // 4, hd // 4)                                   # (8, 4, 4) for hd=16
        self.inv = [1.0 / base ** (torch.arange(0, dm, 2).float() / dm) for dm in self.dims]

    def __call__(self, x, pos):                                                   # x [B,H,N,hd], pos [N,3] long
        out = []
        for ax, (xs, inv) in enumerate(zip(x.split(self.dims, -1), self.inv)):
            ang = pos[:, ax, None].float() * inv                                  # [N, dm/2]
            cos, sin = ang.cos(), ang.sin()
            x1, x2 = xs.chunk(2, -1)                                              # [B,H,N,dm/2] each
            out.append(torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)) # [B,H,N,dm]
        return torch.cat(out, -1)                                                 # [B,H,N,hd]


def block_causal_mask(n_frames, B, S, window=None):
    """Tokens = 1 sink frame + n_frames frames. True = may attend. -> [N,N], N=(1+n_frames)*S"""
    g = torch.cat([torch.full((S,), -1), (torch.arange(n_frames) // B).repeat_interleave(S)])  # block id; sink = -1
    m = g[None, :] <= g[:, None]                       # same block bidirectional, earlier blocks, sink (g=-1) visible to all
    if window is not None:                             # only the last `window` blocks (+ own block, + sink)
        m &= (g[:, None] - g[None, :] <= window) | (g[None, :] == -1)
    return m


def attend(q, k, v, mask=None):
    """q [B,H,Nq,hd], k/v [B,H,Nk,hd], mask [Nq,Nk] bool. Rows with no allowed key output 0."""
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])                          # [B,H,Nq,Nk]
    if mask is None:
        return s.softmax(-1) @ v
    p = s.masked_fill(~mask, -1e30).softmax(-1) * mask.any(-1, keepdim=True)
    return p @ v                                                                  # [B,H,Nq,hd]


class BlockCausalSelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, self.qkv, self.o, self.rope = c, nn.Linear(c.d, 3 * c.d), nn.Linear(c.d, c.d), RollingRoPE3D(c.hd)

    def forward(self, x, pos, ctx=None, mask=None):
        # x [Bt,N,d]; pos [N,3] (remapped time coords of the queries); ctx = (k,v [Bt,H,Nc,hd] PRE-RoPE, cpos [Nc,3])
        Bt, N, _ = x.shape
        q, k, v = self.qkv(x).view(Bt, N, 3, self.c.H, self.c.hd).permute(2, 0, 3, 1, 4)   # 3 x [Bt,H,N,hd], no RoPE yet
        K, V, Kpos = k, v, pos
        if ctx is not None:
            K, V, Kpos = torch.cat([ctx[0], k], 2), torch.cat([ctx[1], v], 2), torch.cat([ctx[2], pos])  # [Bt,H,Nc+N,hd]
        o = attend(self.rope(q, pos), self.rope(K, Kpos), V, mask)                # rotate at use time, with CURRENT coords
        return self.o(o.transpose(1, 2).reshape(Bt, N, self.c.d)), (k, v)         # hand back PRE-RoPE k,v for the cache


# ---------------------------------------------------------------- module 1: rolling KV cache
class RollingKVCache:
    """sink: [L,Bt,H,S,hd] filled once. ring: [L,Bt,H,W,T,hd] preallocated, slot = block_id % W. Stores PRE-RoPE K."""
    def __init__(self, c, Bt):
        self.c, self.n, self.slot_block = c, 0, [-1] * c.W          # n = blocks completed
        self.k_sink = torch.zeros(c.L, Bt, c.H, c.S, c.hd); self.v_sink = torch.zeros_like(self.k_sink)
        self.k_hist = torch.zeros(c.L, Bt, c.H, c.W, c.T, c.hd);    self.v_hist = torch.zeros_like(self.k_hist)

    def prefill_sink(self, l, k, v):                                 # k,v [Bt,H,S,hd], once per session
        self.k_sink[l], self.v_sink[l] = k.detach(), v.detach()

    def slots(self):                                                 # physical slots, oldest -> newest
        m = min(self.n, self.c.W)
        return torch.tensor([(self.n - m + i) % self.c.W for i in range(m)], dtype=torch.long)

    def get_kv(self, l):                                             # -> k,v [Bt,H,S+m*T,hd], pos [S+m*T,3]
        Bt, H, hd, T = self.k_sink.shape[1], self.c.H, self.c.hd, self.c.T
        idx = self.slots()                                           # [m]
        kh = self.k_hist[l][:, :, idx].reshape(Bt, H, -1, hd)        # [Bt,H,m*T,hd] copy, oldest first
        vh = self.v_hist[l][:, :, idx].reshape(Bt, H, -1, hd)
        return torch.cat([self.k_sink[l], kh], 2), torch.cat([self.v_sink[l], vh], 2), self.ctx_pos()

    def append_block(self, l, k, v):                                 # k,v [Bt,H,T,hd]; slot is overwritten after it was read
        s = self.n % self.c.W
        self.k_hist[l][:, :, s], self.v_hist[l][:, :, s] = k.detach(), v.detach()

    def advance(self):                                               # call once per block, after all layers wrote
        self.slot_block[self.n % self.c.W] = self.n
        self.n += 1

    # ---- window-relative time remap: sink = 0, history blocks right behind the current one, current ends at W*B+B
    def cur_t0(self): return 1 + min(self.n, self.c.W) * self.c.B    # first frame of the current block; capped at W*B+1
    def block_times(self): m = min(self.n, self.c.W); return [self.cur_t0() - (m - i) * self.c.B for i in range(m)]
    def cur_pos(self): return grid_pos(self.cur_t0(), self.c.B, self.c.h, self.c.w)          # [T,3]
    def ctx_pos(self):                                                                       # [S+m*T,3]
        c = self.c
        return torch.cat([grid_pos(0, 1, c.h, c.w)] + [grid_pos(t, c.B, c.h, c.w) for t in self.block_times()])
    def length(self): return self.c.S + min(self.n, self.c.W) * self.c.T


# ---------------------------------------------------------------- module 3: temporal-local audio cross attention
def audio_mask(f0, nf, c, Ta):
    """Latent frames f0..f0+nf-1 -> (abs audio index of each key [Nk], mask [nf*S, Nk]). Frame f sees [(f-lb)*AF, (f+1+la)*AF)."""
    kidx = torch.arange((f0 - c.lb) * c.AF, (f0 + nf + c.la) * c.AF)               # [Nk] keys needed by this chunk
    f = torch.arange(f0, f0 + nf).repeat_interleave(c.S)                           # [nf*S] frame of each query token
    lo, hi = (f - c.lb) * c.AF, (f + 1 + c.la) * c.AF
    m = (kidx[None] >= lo[:, None]) & (kidx[None] < hi[:, None]) & (kidx[None] >= 0) & (kidx[None] < Ta)
    return kidx, m


def audio_slice(audio, f0, nf, c):                                                 # audio [Bt,Ta,Da] -> feat [Bt,Nk,Da], mask
    kidx, m = audio_mask(f0, nf, c, audio.shape[1])
    ok = (kidx >= 0) & (kidx < audio.shape[1])
    feat = torch.zeros(audio.shape[0], len(kidx), c.Da)
    feat[:, ok] = audio[:, kidx[ok]]                                               # zero-pad outside the stream
    return feat, m


class TemporalLocalAudioCrossAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, self.q, self.kv, self.o = c, nn.Linear(c.d, c.d), nn.Linear(c.Da, 2 * c.d), nn.Linear(c.d, c.d, bias=False)

    def forward(self, x, a, m):                                                    # x [Bt,N,d], a [Bt,Nk,Da], m [N,Nk]
        Bt, N, _ = x.shape
        q = self.q(x).view(Bt, N, self.c.H, self.c.hd).transpose(1, 2)             # [Bt,H,N,hd]
        k, v = self.kv(a).view(Bt, -1, 2, self.c.H, self.c.hd).permute(2, 0, 3, 1, 4)   # 2 x [Bt,H,Nk,hd]
        return self.o(attend(q, k, v, m).transpose(1, 2).reshape(Bt, N, self.c.d))      # rows with empty mask -> exactly 0


# ---------------------------------------------------------------- module 4: the DiT
class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c.d, elementwise_affine=False), nn.LayerNorm(c.d, elementwise_affine=False)
        self.na = nn.LayerNorm(c.d)
        self.mod = nn.Linear(c.d, 6 * c.d)                                         # adaLN: shift/scale/gate for attn and MLP
        self.attn, self.xattn = BlockCausalSelfAttention(c), TemporalLocalAudioCrossAttention(c)
        self.mlp = nn.Sequential(nn.Linear(c.d, 4 * c.d), nn.GELU(), nn.Linear(4 * c.d, c.d))

    def forward(self, x, temb, pos, ctx, mask, a, am):                             # x,temb [Bt,N,d]
        sh1, sc1, g1, sh2, sc2, g2 = self.mod(F.silu(temb)).chunk(6, -1)           # 6 x [Bt,N,d]
        h, kv = self.attn(self.n1(x) * (1 + sc1) + sh1, pos, ctx, mask)
        x = x + (1 + g1) * h                                                       # (1+g): toy init keeps every branch alive
        if a is not None:                                                          # the sink (reference) has no audio
            x = x + self.xattn(self.na(x), a, am)
        return x + (1 + g2) * self.mlp(self.n2(x) * (1 + sc2) + sh2), kv


class MiniStreamingAvatarDiT(nn.Module):
    def __init__(self, c=Cfg()):
        super().__init__()
        self.c = c
        self.inp, self.out = nn.Linear(c.C, c.d), nn.Linear(c.d, c.C)
        self.tmlp = nn.Sequential(nn.Linear(c.d, c.d), nn.SiLU(), nn.Linear(c.d, c.d))
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.L)])
        self.nf, self.fmod = nn.LayerNorm(c.d, elementwise_affine=False), nn.Linear(c.d, 2 * c.d)

    def temb(self, t):                                                             # t [Bt] in [0,1] -> [Bt,1,d]
        fr = torch.exp(-math.log(1000.0) * torch.arange(self.c.d // 2) / (self.c.d // 2))
        a = t[:, None] * 1000 * fr
        return self.tmlp(torch.cat([a.cos(), a.sin()], -1))[:, None]

    def embed(self, x):                                                            # [Bt,nf,h,w,C] -> [Bt,nf*S,d]
        return self.inp(x.reshape(x.shape[0], -1, self.c.C))

    def head(self, x, te):                                                         # [Bt,N,d] -> [Bt,N,C]
        sh, sc = self.fmod(F.silu(te)).chunk(2, -1)
        return self.out(self.nf(x) * (1 + sc) + sh)

    def _layers(self, tok, te, pos, cache, mask, a, am):
        kvs = []
        for l, blk in enumerate(self.blocks):
            tok, kv = blk(tok, te, pos, cache.get_kv(l) if cache is not None else None, mask, a, am)
            kvs.append(kv)
        return tok, kvs                                                            # kvs[l] = (k,v) [Bt,H,N,hd] pre-RoPE

    def prefill_sink(self, ref, cache):                                            # ref [Bt,1,h,w,C]: once per session
        c, tok = self.c, self.embed(ref)                                           # [Bt,S,d]
        _, kvs = self._layers(tok, self.temb(torch.zeros(ref.shape[0])).expand_as(tok), grid_pos(0, 1, c.h, c.w), None, None, None, None)
        for l, (k, v) in enumerate(kvs):
            cache.prefill_sink(l, k, v)

    def step_block(self, x, t, audio_blk, cache, write):                           # x [Bt,B,h,w,C], t [Bt] -> velocity [Bt,B,h,w,C]
        c, tok = self.c, self.embed(x)                                             # [Bt,T,d]
        te = self.temb(t).expand_as(tok)
        h, kvs = self._layers(tok, te, cache.cur_pos(), cache, None, *audio_blk)   # mask=None: block is bidirectional, ctx fully visible
        if write:
            for l, (k, v) in enumerate(kvs):
                cache.append_block(l, k, v)
        return self.head(h, te).view(x.shape)

    def forward_full(self, ref, x, t, audio, causal=True):                         # whole clip at once: x [Bt,F,h,w,C]
        c, Bt, Fr = self.c, x.shape[0], x.shape[1]
        tok = torch.cat([self.embed(ref), self.embed(x)], 1)                       # [Bt,(1+F)*S,d]
        te = torch.cat([self.temb(torch.zeros(Bt)).expand(-1, c.S, -1), self.temb(t).expand(-1, Fr * c.S, -1)], 1)
        pos = torch.cat([grid_pos(0, 1, c.h, c.w), grid_pos(1, Fr, c.h, c.w)])     # absolute time: sink 0, frame f -> 1+f
        mask = block_causal_mask(Fr, c.B if causal else Fr, c.S)                   # teacher: one big block = bidirectional
        a, am = audio_slice(audio, 0, Fr, c)
        am = torch.cat([torch.zeros(c.S, am.shape[1], dtype=torch.bool), am])      # sink rows: no audio
        h, _ = self._layers(tok, te, pos, None, mask, a, am)
        return self.head(h[:, c.S:], te[:, c.S:]).view(x.shape)


def generate_stream(model, ref, audio, n_blocks, steps=4, history_corrupt=False, exit_idx=None, gen=None, trace=None):
    """Block-by-block flow-matching sampler. ref [Bt,1,h,w,C], audio [Bt,Ta,Da] -> [Bt,n_blocks*B,h,w,C], cache.
    exit_idx=None: inference (call under no_grad). exit_idx=s: Self-Forcing training, grad only through denoise step s."""
    c, Bt = model.c, ref.shape[0]
    cache = RollingKVCache(c, Bt)
    with torch.no_grad():
        model.prefill_sink(ref, cache)                                             # sink: written once, never evicted
    ts = torch.linspace(1, 0, steps + 1)[:-1]                                      # 4 steps: 1.0, .75, .5, .25 (then -> 0)
    out = []
    for n in range(n_blocks):
        if trace is not None:
            trace.append((list(cache.slot_block), cache.block_times(), cache.cur_t0()))
        a = audio_slice(audio, n * c.B, c.B, c)                                    # this block's audio + look-ahead context
        x = torch.randn(Bt, c.B, c.h, c.w, c.C, generator=gen)                     # pure-noise block, t = 1
        for i, t in enumerate(ts):
            stop = (i == steps - 1) if exit_idx is None else (i == exit_idx)
            with torch.set_grad_enabled(exit_idx is not None and i == exit_idx):
                v = model.step_block(x, t.expand(Bt), a, cache, write=history_corrupt and stop)  # <-- line 1: noisy history is written by the denoise pass itself
                x0 = x - t * v                                                     # \hat x_0 = x_t - t * v   (flow matching, x_t=(1-t)x0+t*eps)
            if stop:
                break
            tn = ts[i + 1]                                                         # re-noise \hat x_0 to the next level with FRESH noise
            x = (1 - tn) * x0.detach() + tn * torch.randn(x.shape, generator=gen)
        if not history_corrupt:                                                    # <-- line 2: clean history needs one extra t=0 forward
            with torch.no_grad():
                model.step_block(x0.detach(), torch.zeros(Bt), a, cache, write=True)
        cache.advance()
        out.append(x0)
    return torch.cat(out, 1), cache


# ---------------------------------------------------------------- module 5: Self-Forcing + DMD
def dmd_train_step(student, teacher, fake, opt_s, opt_f, ref, audio, n_blocks, steps=4, guidance=3.0, gen=None):
    Bt = ref.shape[0]
    exit_idx = int(torch.randint(0, steps, (1,), generator=gen))                   # random exit step, shared by all blocks
    x, _ = generate_stream(student, ref, audio, n_blocks, steps, False, exit_idx, gen)   # [Bt,F,h,w,C], autoregressive rollout
    # --- 1) student: DMD proxy gradient  (s_real - s_fake  ~  x0_real - x0_fake  up to a positive scale)
    with torch.no_grad():
        t = 0.2 + 0.6 * torch.rand(Bt, generator=gen)
        tt = t.view(Bt, 1, 1, 1, 1)
        xt = (1 - tt) * x.detach() + tt * torch.randn(x.shape, generator=gen)      # re-noise the rollout output
        x0_fake = xt - tt * fake.forward_full(ref, xt, t, audio, causal=False)
        x0_c = xt - tt * teacher.forward_full(ref, xt, t, audio, causal=False)
        x0_u = xt - tt * teacher.forward_full(ref, xt, t, torch.zeros_like(audio), causal=False)
        x0_real = x0_u + guidance * (x0_c - x0_u)                                  # CFG on the real score, as in DMD2
        grad = x0_fake - x0_real
        grad = grad / (x.detach() - x0_real).abs().mean((1, 2, 3, 4), keepdim=True).clamp_min(1e-6)   # DMD normalizer
    loss_dmd = 0.5 * F.mse_loss(x, (x - grad).detach(), reduction="sum") / Bt      # d loss / d x = grad
    opt_s.zero_grad(); loss_dmd.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt_s.step()
    # --- 2) fake score: ordinary flow-matching regression on the student's samples
    xd = x.detach()
    t2 = torch.rand(Bt, generator=gen); t2v = t2.view(Bt, 1, 1, 1, 1)
    eps = torch.randn(xd.shape, generator=gen)
    loss_fake = F.mse_loss(fake.forward_full(ref, (1 - t2v) * xd + t2v * eps, t2, audio, causal=False), eps - xd)
    opt_f.zero_grad(); loss_fake.backward(); opt_f.step()
    return loss_dmd.item(), loss_fake.item(), gnorm.item(), exit_idx


# ===== tests (not part of the model) =====================================================================
def _count(model):
    n = [0]
    orig = model.step_block
    def wrapped(*a, **k): n[0] += 1; return orig(*a, **k)
    model.step_block = wrapped
    return n


def test_rope_pre_vs_post(c):
    rope = RollingRoPE3D(c.hd)
    q, k = torch.randn(1, 1, 1, c.hd), torch.randn(1, 1, 1, c.hd)
    P = lambda t: torch.tensor([[t, 0, 0]])
    sc = lambda tq, tk: (rope(q, P(tq)) * rope(k, P(tk))).sum().item()
    assert abs(sc(7, 3) - sc(107, 103)) < 1e-4                          # RoPE logits only see the relative distance
    cache = RollingKVCache(c, 1)
    train = sc(c.W * c.B + 1, 0)                                        # training: sink 0, current block at W*B+1
    cache.n = 500
    assert cache.cur_t0() == c.W * c.B + 1 and abs(sc(cache.cur_t0(), 0) - train) < 1e-6   # Pre-RoPE + remap: identical at block 500
    post = sc(1 + 500 * c.B, 0)                                         # sink K rotated at 0, query at absolute coordinate
    assert abs(post - train) > 1e-2
    print(f"[ok] pre/post-RoPE: sink logit @ block 500 remapped={sc(cache.cur_t0(), 0):+.4f} == train {train:+.4f}; absolute={post:+.4f}")


def test_stream_equals_full(model, c):
    Bt, nb = 2, c.W + 1                                                 # blocks 0..W: window never truncates
    ref, x = torch.randn(Bt, 1, c.h, c.w, c.C), torch.randn(Bt, nb * c.B, c.h, c.w, c.C)
    audio, t = torch.randn(Bt, nb * c.B * c.AF, c.Da), torch.full((Bt,), 0.6)
    with torch.no_grad():
        full = model.forward_full(ref, x, t, audio, causal=True)
        cache = RollingKVCache(c, Bt); model.prefill_sink(ref, cache)
        outs = []
        for n in range(nb):
            outs.append(model.step_block(x[:, n * c.B:(n + 1) * c.B], t, audio_slice(audio, n * c.B, c.B, c), cache, write=True))
            cache.advance()
    err = (torch.cat(outs, 1) - full).abs().max().item()
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-5), err
    print(f"[ok] streaming(cache) == full block-causal forward, {nb} blocks, max|diff|={err:.2e}")


def test_constant_memory(model, c):
    Bt = 1
    ref, audio = torch.randn(Bt, 1, c.h, c.w, c.C), torch.randn(Bt, 60 * c.B * c.AF, c.Da)
    cache = RollingKVCache(c, Bt); model.prefill_sink(ref, cache)
    ptr, numel, lens, tmax = cache.k_hist.data_ptr(), cache.k_hist.numel(), [], 0
    with torch.no_grad():
        for n in range(60):
            v = model.step_block(torch.randn(Bt, c.B, c.h, c.w, c.C), torch.full((Bt,), .5), audio_slice(audio, n * c.B, c.B, c), cache, write=True)
            lens.append(cache.length()); tmax = max(tmax, int(cache.ctx_pos()[:, 0].max()), int(cache.cur_pos()[:, 0].max()))
            cache.advance(); assert torch.isfinite(v).all()
    assert lens[c.W:] == [c.S + c.W * c.T] * (60 - c.W) and lens[:c.W + 1] == [c.S + min(i, c.W) * c.T for i in range(c.W + 1)]
    assert cache.k_hist.data_ptr() == ptr and cache.k_hist.numel() == numel            # no reallocation, no growth
    assert tmax <= (c.W + 1) * c.B, tmax                                               # time coords stay in [0, (W+1)*B]
    print(f"[ok] 60 blocks: ctx tokens {lens[0]}->{lens[c.W]} then constant {lens[-1]}; ring buffer {numel*4/1024:.1f} KiB fixed; max time coord {tmax} <= {(c.W+1)*c.B}")


def test_audio_locality(c):
    torch.manual_seed(1)
    Fr, Ta = 6, 6 * c.AF
    xa = TemporalLocalAudioCrossAttention(c)
    x, a = torch.randn(1, Fr * c.S, c.d), torch.randn(1, Ta, c.Da)
    feat, m = audio_slice(a, 0, Fr, c)
    y = xa(x, feat, m)
    f = 3                                                                              # perturb everything outside frame 3's window
    lo, hi = (f - c.lb) * c.AF, (f + 1 + c.la) * c.AF
    a2 = a.clone(); a2[:, :lo] += 5; a2[:, hi:] += 5
    y2 = xa(x, audio_slice(a2, 0, Fr, c)[0], m)
    rows = slice(f * c.S, (f + 1) * c.S)
    assert torch.equal(y[:, rows], y2[:, rows]) and not torch.allclose(y[:, :c.S], y2[:, :c.S])   # frame 3 unchanged, frame 0 sees the change
    ref = torch.cat([attend(xa.q(x[:, g * c.S:(g + 1) * c.S]).view(1, c.S, c.H, c.hd).transpose(1, 2),
                            *xa.kv(a[:, max(0, (g - c.lb) * c.AF):min(Ta, (g + 1 + c.la) * c.AF)]).view(1, -1, 2, c.H, c.hd).permute(2, 0, 3, 1, 4)
                            ).transpose(1, 2).reshape(1, c.S, c.d) for g in range(Fr)], 1)   # per-frame slicing, no mask
    assert torch.allclose(y, xa.o(ref), atol=1e-5)
    print(f"[ok] audio locality: frame {f} output ignores audio outside [{lo},{hi}); mask == per-frame slicing; each frame sees <= {(1+c.lb+c.la)*c.AF} keys")


def test_history_corrupt(model, c):
    ref, audio = torch.randn(1, 1, c.h, c.w, c.C), torch.randn(1, 6 * c.B * c.AF, c.Da)
    res = {}
    for hc in (False, True):
        n = _count(model)
        with torch.no_grad():
            x, cache = generate_stream(model, ref, audio, 6, steps=4, history_corrupt=hc, gen=torch.Generator().manual_seed(0))
        res[hc] = x
        assert x.shape == (1, 6 * c.B, c.h, c.w, c.C) and torch.isfinite(x).all() and cache.length() == c.S + c.W * c.T
        print(f"[ok] history_corrupt={hc!s:5}: {n[0]} DiT forwards for 6 blocks x 4 steps ({n[0]//6}/block), cache ctx={cache.length()} tokens")
        del model.step_block
    assert not torch.allclose(res[False], res[True])


def test_dmd(c):
    torch.manual_seed(0)
    teacher, student, fake = MiniStreamingAvatarDiT(c), MiniStreamingAvatarDiT(c), MiniStreamingAvatarDiT(c)
    student.load_state_dict(teacher.state_dict()); fake.load_state_dict(teacher.state_dict())
    for p in teacher.parameters(): p.requires_grad_(False)
    opt_s, opt_f = torch.optim.AdamW(student.parameters(), 1e-3), torch.optim.AdamW(fake.parameters(), 1e-3)
    ref, audio, gen = torch.randn(2, 1, c.h, c.w, c.C), torch.randn(2, 4 * c.B * c.AF, c.Da), torch.Generator().manual_seed(0)
    s0, f0 = [p.detach().clone() for p in student.parameters()], [p.detach().clone() for p in fake.parameters()]
    t0 = [p.detach().clone() for p in teacher.parameters()]
    for i in range(2):
        ld, lf, gn, ex = dmd_train_step(student, teacher, fake, opt_s, opt_f, ref, audio, 4, 4, 3.0, gen)
        assert math.isfinite(ld) and math.isfinite(lf) and math.isfinite(gn) and gn > 0
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in list(student.parameters()) + list(fake.parameters()))
        print(f"[ok] step {i}: exit_step={ex} loss_dmd={ld:.4f} loss_fake={lf:.4f} |grad_student|={gn:.3f}")
    ds = sum((p - q).abs().sum().item() for p, q in zip(student.parameters(), s0))
    df = sum((p - q).abs().sum().item() for p, q in zip(fake.parameters(), f0))
    assert ds > 0 and df > 0 and all(torch.equal(p, q) for p, q in zip(teacher.parameters(), t0))
    print(f"[ok] DMD: student moved (L1 {ds:.3f}), fake_score moved (L1 {df:.3f}), teacher frozen")


def plot(model, c, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(2, 2, figsize=(13, 11))
    # (a) block-causal self-attention mask: 12 frames = 6 blocks, window W=3
    Fr = 12; m = block_causal_mask(Fr, c.B, c.S, window=c.W).numpy()
    ax[0, 0].imshow(m, cmap="Blues", vmin=0, vmax=1.4, interpolation="nearest")
    edges = [c.S - .5] + [c.S + b * c.T - .5 for b in range(1, Fr // c.B)]
    for e in edges: ax[0, 0].axhline(e, color="k", lw=.8); ax[0, 0].axvline(e, color="k", lw=.8)
    ax[0, 0].set_title(f"(a) Block-causal self-attn mask (real code)\n6 blocks x {c.B} frames x {c.S} tokens, window W={c.W}, sink visible to all", fontsize=10)
    ax[0, 0].set_xlabel("key token (sink | block 0 .. 5)"); ax[0, 0].set_ylabel("query token")
    # (b) audio mask
    Fa = 6; kidx, am = audio_mask(0, Fa, c, Fa * c.AF)
    ok = (kidx >= 0) & (kidx < Fa * c.AF)
    ax[0, 1].imshow(am[:, ok].numpy(), cmap="Greens", vmin=0, vmax=1.4, aspect="auto", interpolation="nearest")
    for f in range(1, Fa): ax[0, 1].axhline(f * c.S - .5, color="k", lw=.5)
    ax[0, 1].set_title(f"(b) Temporal-local audio cross-attn mask (real code)\nframe f sees audio feats [(f-{c.lb})*{c.AF}, (f+1+{c.la})*{c.AF}); {c.AF} feats/frame @50 Hz", fontsize=10)
    ax[0, 1].set_xlabel("audio feature index (50 Hz)"); ax[0, 1].set_ylabel("query token (grouped by latent frame)")
    # (c),(d): trace of 10 streaming blocks through the real cache
    tr = []
    with torch.no_grad():
        generate_stream(model, torch.randn(1, 1, c.h, c.w, c.C), torch.randn(1, 10 * c.B * c.AF, c.Da), 10, 2, False, trace=tr)
    cols = ["sink"] + [f"hist\n-{c.W - i}" for i in range(c.W)] + ["current"]
    M = np.full((10, len(cols)), np.nan); P = np.full((10, c.W), np.nan); Pid = np.full((10, c.W), -1)
    for n, (sb, bt, cur) in enumerate(tr):
        M[n, 0], M[n, -1] = 0, cur
        for i, t in enumerate(bt): M[n, 1 + c.W - len(bt) + i] = t
        for s, b in enumerate(sb):
            if b >= 0: P[n, s], Pid[n, s] = n - b, b
    ax[1, 0].imshow(M, cmap="viridis", aspect="auto", vmin=0, vmax=(c.W + 1) * c.B)
    for (r, q), v in np.ndenumerate(M):
        if not np.isnan(v): ax[1, 0].text(q, r, f"{int(v)}", ha="center", va="center", color="w", fontsize=9)
    ax[1, 0].set_xticks(range(len(cols))); ax[1, 0].set_xticklabels(cols, fontsize=8)
    ax[1, 0].set_title(f"(c) Remapped time coordinate of each context block (first frame)\nsink fixed at 0; current block stops at {c.W * c.B + 1}", fontsize=10)
    ax[1, 0].set_ylabel("streaming block n")
    ax[1, 0].set_yticks(range(10))
    ax[1, 1].imshow(P, cmap="magma_r", aspect="auto", vmin=0, vmax=c.W)
    for (r, q), v in np.ndenumerate(P):
        ax[1, 1].text(q, r, "empty" if np.isnan(v) else f"b{Pid[r, q]}", ha="center", va="center", color="k" if np.isnan(v) or v < 2 else "w", fontsize=9)
    ax[1, 1].set_xticks(range(c.W)); ax[1, 1].set_xticklabels([f"slot {s}" for s in range(c.W)])
    ax[1, 1].set_title(f"(d) Physical ring-buffer slots before block n is processed\ncolor = age (dark = oldest), slot = block_id % W, W={c.W}", fontsize=10)
    ax[1, 1].set_yticks(range(10))
    plt.tight_layout(); os.makedirs(os.path.dirname(path), exist_ok=True); plt.savefig(path, dpi=130); plt.close()
    print(f"[ok] figure -> {path}")


if __name__ == "__main__":
    t0 = time.time(); torch.manual_seed(0)
    c = Cfg(); model = MiniStreamingAvatarDiT(c).eval()
    print(f"params: {sum(p.numel() for p in model.parameters()):,}  tokens/frame S={c.S}, tokens/block T={c.T}, window W={c.W}")
    test_rope_pre_vs_post(c)
    test_stream_equals_full(model, c)
    test_constant_memory(model, c)
    test_audio_locality(c)
    test_history_corrupt(model, c)
    test_dmd(c)
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    plot(model, c, os.path.join(root, "assets", "streaming-avatar-from-scratch", "block_causal_masks.png"))
    print(f"all tests passed in {time.time() - t0:.1f}s")
