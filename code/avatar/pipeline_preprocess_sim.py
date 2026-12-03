"""Speaker-specific 2D video avatar pipeline: CPU checks for the two core tools (a few seconds).

Part 1  preprocessing tools: EMA crop-box smoothing, energy VAD, speech/silence ratio sampling,
        1+4k slicer, time-block held-out split, cross-time reference-frame sampler, +-40 ms sync filter.
Part 2  hierarchical LoRA injector on a mini video DiT: group by module name, per-group rank,
        parameter share, frozen layers get zero grad, LoRA layers update, merge == unmerged (atol 1e-5).

Run: /Users/chaowang/Develop/venv_aas/bin/python code/avatar/pipeline_preprocess_sim.py
Writes assets/avatar-data-and-finetune-pipeline/pipeline_slice_and_lora.png
"""
import math
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FPS = 25
SR = 16000
rng = np.random.default_rng(0)
torch.manual_seed(0)


# ============================================================ Part 1: preprocessing tools
def ema_smooth(box, alpha=0.15):
    """Exponential moving average of (cx, cy, size) crop boxes; box: (T, 3)."""
    out = np.empty_like(box)
    out[0] = box[0]
    for t in range(1, len(box)):
        out[t] = alpha * box[t] + (1 - alpha) * out[t - 1]
    return out


def synth_long_video(total_s=600):
    """Synthetic 'long single-speaker video': waveform + per-frame flags.
    Returns wav, truth speech mask (per frame), bad mask (shot cut / looking down at notes)."""
    n_fr = total_s * FPS
    speech = np.zeros(n_fr, bool)
    t = 0
    while t < n_fr:
        L = int(rng.uniform(3, 9) * FPS)  # a sentence-group of speech
        speech[t:t + L] = True
        t += L + int(rng.uniform(1.2, 3.0) * FPS)  # a pause / listening gap
    bad = np.zeros(n_fr, bool)
    for s in rng.choice(np.arange(200, n_fr - 200), 6, replace=False):  # 6 bad spans of 1-2 s
        bad[s:s + int(rng.uniform(1, 2) * FPS)] = True
    wav = np.empty(n_fr * (SR // FPS), np.float32)
    spf = SR // FPS
    for i in range(n_fr):
        amp = 0.15 if speech[i] else 0.004  # breathing / room noise in pauses
        wav[i * spf:(i + 1) * spf] = amp * rng.standard_normal(spf)
    return wav, speech, bad


def frame_energy(wav):
    spf = SR // FPS
    x = wav[: len(wav) // spf * spf].reshape(-1, spf)
    return np.sqrt((x ** 2).mean(1))


def energy_vad(e, hang=5, min_speech=10, merge_gap=8):
    """Tiny energy VAD (stand-in for Silero VAD get_speech_timestamps): adaptive threshold between the
    noise floor and speech level, hangover smoothing, gap merging, min-duration filtering.
    Returns list of (start, end) frame intervals."""
    lo, hi = np.percentile(e, 10), np.percentile(e, 90)
    m = e > lo + 0.25 * (hi - lo)
    segs, s = [], None
    for i, v in enumerate(m):
        if v and s is None:
            s = i
        if not v and s is not None:
            segs.append([s, i]); s = None
    if s is not None:
        segs.append([s, len(m)])
    merged = []
    for a, b in segs:
        if merged and a - merged[-1][1] <= merge_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, min(b + hang, len(m))) for a, b in merged if b - a >= min_speech]


def complement(segs, n, bad, min_len=1 * FPS, pad=3):
    """Silence / listening candidates = gaps between speech, trimmed by `pad` frames from the speech edges
    (breath-in / lip-closing tails belong to speech) and split at bad frames (cut, looking down)."""
    out, prev = [], 0
    for a, b in list(segs) + [(n, n)]:
        g0, g1 = prev + pad, a - pad
        prev = b
        if g1 - g0 < min_len:
            continue
        s = g0
        for i in range(g0, g1 + 1):
            if i == g1 or bad[i]:
                if i - s >= min_len:
                    out.append((s, i))
                s = i + 1
    return out


def slice_1p4k(seg, kmin=8, kmax=24, drop_bad=None):
    """Cut [a,b) into non-overlapping clips whose length is exactly 1+4k (k in [kmin,kmax]),
    greedy longest-first; remainders shorter than 1+4*kmin are dropped (never padded)."""
    a, b = seg
    clips = []
    while True:
        k = min(kmax, (b - a - 1) // 4)
        if k < kmin:
            break
        L = 1 + 4 * k
        clips.append((a, a + L))
        a += L
    return clips


def bad_free(clips, bad):
    return [c for c in clips if not bad[c[0]:c[1]].any()]


def holdout_blocks(n_fr, block_s=30, every=10, guard_s=1.0):
    """Time-block split: block j is held out iff j % every == every-1. Training clips must lie in a train
    block and stay `guard_s` away from held-out blocks, so no sentence is split across the two sets."""
    B = block_s * FPS
    held = [(j * B, (j + 1) * B) for j in range(n_fr // B) if j % every == every - 1]
    return held, int(guard_s * FPS)


def in_interval(c, iv, margin=0):
    return c[0] < iv[1] + margin and c[1] > iv[0] - margin


def sample_ratio(speech_clips, sil_clips, lo=0.15, hi=0.20, seed=0):
    """Pick silence clips so that silence frames / total frames lands in [lo, hi]."""
    r = np.random.default_rng(seed)
    sp = sum(b - a for a, b in speech_clips)
    order = r.permutation(len(sil_clips))
    chosen, acc = [], 0
    target = 0.5 * (lo + hi)
    for i in order:
        a, b = sil_clips[i]
        if (acc + b - a) / (sp + acc + b - a) <= hi:
            chosen.append(sil_clips[i]); acc += b - a
        if acc / (sp + acc) >= target:
            break
    return chosen, acc / (sp + acc)


def sample_ref_frames(clips, min_dist_s=20.0, seed=0):
    """For each training clip draw a reference frame from a *different time period* (>= min_dist_s away,
    from another training clip). Prevents memorising the background / start pose of the current clip."""
    r = np.random.default_rng(seed)
    mids = np.array([(a + b) / 2 for a, b in clips])
    refs = []
    for i, (a, b) in enumerate(clips):
        far = np.where(np.abs(mids - mids[i]) >= min_dist_s * FPS)[0]
        j = int(r.choice(far))
        refs.append(int(r.integers(clips[j][0], clips[j][1])))
    return refs


def sync_offset_ms(energy, mouth, max_lag=4):
    """Audio-energy vs mouth-opening cross-correlation, parabolic sub-frame peak. >0: video lags audio."""
    e = (energy - energy.mean()) / (energy.std() + 1e-8)
    m = (mouth - mouth.mean()) / (mouth.std() + 1e-8)
    lags = np.arange(-max_lag, max_lag + 1)
    cc = np.array([np.mean(e[max_lag:-max_lag] * np.roll(m, -l)[max_lag:-max_lag]) for l in lags])
    k = int(cc.argmax())
    if 0 < k < len(cc) - 1:
        y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
    else:
        d = 0.0
    return (lags[k] + d) * 1000 / FPS


def part1():
    total_s = 600
    wav, truth, bad = synth_long_video(total_s)
    n = len(truth)
    e = frame_energy(wav)

    # --- Step 1.2 crop box jitter
    base = np.stack([np.full(n, 320.0), np.full(n, 240.0), np.full(n, 256.0)], 1)
    raw = base + rng.normal(0, [3.0, 3.0, 2.0], (n, 3))  # detector jitter (px)
    sm = ema_smooth(raw, 0.15)
    j_raw, j_sm = np.abs(np.diff(raw, axis=0)).mean(), np.abs(np.diff(sm, axis=0)).mean()
    assert j_sm < 0.3 * j_raw
    print(f"[1.2] crop-box frame-to-frame jitter {j_raw:.2f}px -> {j_sm:.2f}px after EMA(alpha=0.15)")

    # --- Step 1.3 VAD
    segs = energy_vad(e)
    pred = np.zeros(n, bool)
    for a, b in segs:
        pred[a:b] = True
    iou = (pred & truth).sum() / (pred | truth).sum()
    assert iou > 0.95, iou
    print(f"[1.3] VAD found {len(segs)} speech segments, frame IoU vs truth = {iou:.3f}")

    # --- slice to 1+4k
    sp_clips = bad_free([c for s in segs for c in slice_1p4k(s)], bad)
    sil_cand = complement(segs, n, bad)
    sil_clips = bad_free([c for s in sil_cand for c in slice_1p4k(s, kmin=6, kmax=12)], bad)
    for a, b in sp_clips + sil_clips:
        assert (b - a - 1) % 4 == 0 and b - a >= 1 + 4 * 6, (a, b)
        assert not bad[a:b].any()
    # --- ratio
    sil_pick, ratio = sample_ratio(sp_clips, sil_clips)
    assert 0.15 <= ratio <= 0.20, ratio
    print(f"[1.3] clips: {len(sp_clips)} speech + {len(sil_pick)}/{len(sil_clips)} silence; "
          f"all lengths 1+4k; silence share = {ratio:.3f} (target 0.15-0.20)")
    # silence clips must contain no speech
    for a, b in sil_pick:
        assert truth[a:b].mean() < 0.02

    # --- hold-out split (time blocks)
    held, guard = holdout_blocks(n)
    allc = [(c, "speech") for c in sp_clips] + [(c, "silence") for c in sil_pick]
    train, test = [], []
    dropped = 0
    for c, kind in allc:
        in_test = any(in_interval(c, h) for h in held)
        near = any(in_interval(c, h, guard) for h in held)
        if in_test:
            # a clip belongs to the test set only if fully inside one held-out block
            if any(h[0] <= c[0] and c[1] <= h[1] for h in held):
                test.append((c, kind))
            else:
                dropped += 1
        elif near:
            dropped += 1
        else:
            train.append((c, kind))
    tr_iv, te_iv = [c for c, _ in train], [c for c, _ in test]
    for a in tr_iv:
        for b in te_iv:
            assert a[1] <= b[0] or b[1] <= a[0]
    min_gap = min(min(abs(a[0] - b[1]), abs(b[0] - a[1])) for a in tr_iv for b in te_iv)
    assert min_gap >= guard
    print(f"[hold-out] train {len(train)} clips / test {len(test)} clips / boundary-dropped {dropped}; "
          f"zero overlap, min train-test gap = {min_gap / FPS:.1f}s")

    # --- reference frames from different periods
    refs = sample_ref_frames(tr_iv, 20.0)
    for (a, b), r_ in zip(tr_iv, refs):
        assert abs(r_ - (a + b) / 2) >= 20 * FPS - (b - a)  # far from the current clip
        assert not any(h[0] <= r_ < h[1] for h in held)  # never from the held-out set
    dist = np.array([abs(r_ - (a + b) / 2) / FPS for (a, b), r_ in zip(tr_iv, refs)])
    print(f"[ref] reference frame distance to its clip: min {dist.min():.1f}s, median {np.median(dist):.1f}s; "
          "none from held-out blocks")

    # --- Step 1.4 sync filter (+-40 ms)
    seg_e = e[:FPS * 40]
    ok = {}
    for true_ms in [0, 20, 80, -120]:
        shift = true_ms / 1000 * FPS
        t = np.arange(len(seg_e))
        # mouth opening = smoothed energy resampled with a (possibly fractional) delay
        mouth = np.interp(t - shift, t, seg_e) + 0.0005 * rng.standard_normal(len(t))
        est = sync_offset_ms(seg_e, mouth)
        keep = abs(est) <= 40
        ok[true_ms] = (est, keep)
        assert keep == (abs(true_ms) <= 40), (true_ms, est)
    print("[1.4] sync filter (|offset|<=40ms keep): " +
          ", ".join(f"true {k:+d}ms->est {v[0]:+.0f}ms {'keep' if v[1] else 'drop'}" for k, v in ok.items()))
    return dict(e=e, truth=truth, segs=segs, sp=sp_clips, sil=sil_pick, held=held, train=tr_iv, test=te_iv,
                refs=refs, n=n)


# ============================================================ Part 2: hierarchical LoRA injector
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r, alpha, group):
        super().__init__()
        self.base, self.r, self.scale, self.group = base, r, alpha / r, group
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.merged = False

    def forward(self, x):
        y = self.base(x)
        return y if self.merged else y + self.scale * F.linear(F.linear(x, self.A), self.B)

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight += self.scale * self.B @ self.A
            self.merged = True


class Attn(nn.Module):
    def __init__(self, d, h, d_ctx=None):
        super().__init__()
        self.h = h
        self.to_q, self.to_k, self.to_v, self.to_o = (nn.Linear(d, d), nn.Linear(d_ctx or d, d),
                                                      nn.Linear(d_ctx or d, d), nn.Linear(d, d))

    def forward(self, x, ctx=None):
        ctx = x if ctx is None else ctx
        B, L, D = x.shape
        sp = lambda z: z.view(B, -1, self.h, D // self.h).transpose(1, 2)
        o = F.scaled_dot_product_attention(sp(self.to_q(x)), sp(self.to_k(ctx)), sp(self.to_v(ctx)))
        return self.to_o(o.transpose(1, 2).reshape(B, L, D))


class Block(nn.Module):
    """x: (B, T, N, D) video tokens. spatial attn over N, temporal attn over T, audio cross-attn, FFN."""

    def __init__(self, d=48, h=4, d_a=32):
        super().__init__()
        self.spatial_attn, self.temporal_attn = Attn(d, h), Attn(d, h)
        self.audio_cross_attn = Attn(d, h, d_a)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n1, self.n2, self.n3, self.n4 = (nn.LayerNorm(d) for _ in range(4))

    def forward(self, x, a):  # a: (B, T, d_a): per-frame audio feature
        B, T, N, D = x.shape
        y = self.n1(x).reshape(B * T, N, D)
        x = x + self.spatial_attn(y).view(B, T, N, D)
        y = self.n2(x).permute(0, 2, 1, 3).reshape(B * N, T, D)
        x = x + self.temporal_attn(y).view(B, N, T, D).permute(0, 2, 1, 3)
        y = self.n3(x).reshape(B * T, N, D)
        ctx = a.reshape(B * T, 1, -1)  # each frame attends to its aligned audio token
        x = x + self.audio_cross_attn(y, ctx).view(B, T, N, D)
        return x + self.ffn(self.n4(x))


class MiniVideoDiT(nn.Module):
    def __init__(self, depth=3, d=48):
        super().__init__()
        self.inp, self.out = nn.Linear(8, d), nn.Linear(d, 8)
        self.blocks = nn.ModuleList(Block(d) for _ in range(depth))

    def forward(self, z, a):
        x = self.inp(z)
        for b in self.blocks:
            x = b(x, a)
        return self.out(x)


# (regex on module path, group, rank, alpha): first match wins
RULES = [
    (r"audio_cross_attn\.to_[qkvo]$", "L-audio", 16, 16),
    (r"temporal_attn\.to_[qkvo]$", "L-temporal", 4, 4),
    (r"(spatial_attn\.to_[qkvo]|ffn\.\d+)$", "L-spatial", 8, 8),
]


def inject_hier_lora(model, rules=RULES):
    for p in model.parameters():
        p.requires_grad_(False)
    hits = []
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear):
                for pat, grp, r, al in rules:
                    if re.search(pat, full):
                        setattr(mod, child_name, LoRALinear(child, r, al, grp))
                        hits.append((full, grp))
                        break
    return hits


def part2():
    model = MiniVideoDiT()
    z = torch.randn(2, 5, 6, 8)
    a = torch.randn(2, 5, 32)
    tgt = torch.randn(2, 5, 6, 8)
    n_base = sum(p.numel() for p in model.parameters())
    hits = inject_hier_lora(model)
    groups = {}
    for m in model.modules():
        if isinstance(m, LoRALinear):
            groups.setdefault(m.group, 0)
            groups[m.group] += m.A.numel() + m.B.numel()
    n_lora = sum(groups.values())
    n_inj = len(hits)
    assert set(groups) == {"L-audio", "L-temporal", "L-spatial"}
    print(f"[LoRA] base params {n_base}, injected {n_inj} Linear layers, LoRA params {n_lora} "
          f"({100 * n_lora / n_base:.1f}% of base)")
    for g, v in groups.items():
        print(f"       {g:11s} {v:6d} params ({100 * v / n_lora:5.1f}% of LoRA)")
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) == n_lora  # only A/B train
    opt = torch.optim.AdamW(trainable, lr=1e-2)
    for step in range(3):
        opt.zero_grad()
        loss = F.mse_loss(model(z, a), tgt)
        loss.backward()
        if step == 0:  # B=0 at init: only B receives gradient
            for m in model.modules():
                if isinstance(m, LoRALinear):
                    assert m.A.grad.abs().max() == 0 and m.B.grad.abs().max() > 0
        opt.step()
    for n_, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, n_
        else:
            assert p.grad is None, n_  # frozen layers: zero gradient (never created)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            assert m.B.abs().max() > 0 and m.A.grad.abs().max() > 0
    model.eval()
    with torch.no_grad():
        y0 = model(z, a)
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.merge()
        y1 = model(z, a)
    assert torch.allclose(y0, y1, atol=1e-5), (y0 - y1).abs().max()
    print(f"[LoRA] frozen layers grad=None, LoRA layers updated; merged vs unmerged max|diff| = "
          f"{(y0 - y1).abs().max():.2e} (atol 1e-5)")
    return groups, n_base


# ============================================================ plot
def plot(d, groups, n_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(11, 9.5), gridspec_kw={"height_ratios": [1.6, 0.7, 1.2]})
    t = np.arange(len(d["e"])) / FPS
    lo, hi = 0, 160
    a0 = ax[0]
    a0.plot(t, d["e"], color="#555", lw=0.6, label="frame RMS energy")
    for a, b in d["held"]:
        a0.axvspan(a / FPS, b / FPS, color="#b3402f", alpha=0.18, lw=0)
    a0.set_xlim(0, 600)
    a0.set_ylabel("RMS energy")
    a0.set_title("Synthetic 10-min video: energy, VAD clips and time-block hold-out (red = held-out blocks)")
    a0.plot([], [], color="#b3402f", alpha=0.3, lw=8, label="held-out time block")
    a0.set_ylim(0, 0.22)
    a0.legend(loc="upper right", ncol=2)
    a1 = ax[1]
    for (a, b) in d["sp"]:
        a1.broken_barh([(a / FPS, (b - a) / FPS)], (0.55, 0.35), color="#2f5d8a")
    for (a, b) in d["sil"]:
        a1.broken_barh([(a / FPS, (b - a) / FPS)], (0.1, 0.35), color="#3f7a4f")
    a1.set_xlim(0, 600); a1.set_yticks([0.275, 0.725]); a1.set_yticklabels(["silence/listen", "speech"])
    for a, b in d["held"]:
        a1.axvspan(a / FPS, b / FPS, color="#b3402f", alpha=0.18, lw=0)
    a1.set_xlabel("time (s)  [1+4k clips: blue = speech, green = sampled silence (15-20%)]")
    a2 = ax[2]
    names = list(groups)
    vals = [groups[k] for k in names]
    tot = sum(vals)
    bars = a2.barh(names, [100 * v / tot for v in vals], color=["#b5651d", "#6a4c93", "#3f7a4f"][: len(names)])
    ranks = {"L-audio": 16, "L-temporal": 4, "L-spatial": 8}
    for bar, k, v in zip(bars, names, vals):
        a2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"rank {ranks[k]} | {v} params | {100 * v / tot:.1f}%", va="center")
    a2.set_xlim(0, 100)
    a2.set_xlabel(f"share of LoRA parameters (%)  [LoRA total = {100 * tot / n_base:.1f}% of {n_base} base params]")
    a2.set_title("Hierarchical LoRA: parameter share per module group")
    plt.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "avatar-data-and-finetune-pipeline",
                       "pipeline_slice_and_lora.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=130)
    print("saved", os.path.normpath(out))


if __name__ == "__main__":
    d = part1()
    groups, n_base = part2()
    plot(d, groups, n_base)
    print("ALL CHECKS PASSED")
