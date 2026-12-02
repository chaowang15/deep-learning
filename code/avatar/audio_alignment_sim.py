"""CPU toy experiment for the audio-driven lip-sync post (a few seconds, numpy + matplotlib only).

1. Index check: 16 kHz waveform -> 50 Hz Wav2Vec2 features -> 25 fps video -> 4x causal-VAE latent frames
   (and 12.5 Hz Mimi tokens).
2. Synthetic speech envelope + mouth-opening curve whose true motion LEADS the sound by 120 ms
   (co-articulation).  Three causal mappings are fitted with ridge regression:
     (1) past only, 0 ms look-ahead;  (2) local window with 160 ms look-ahead;  (3) over-long smoothing window.
   Compare MSE / correlation against latency, and the effect of an A/V offset of +-20/40 ms.

    python code/avatar/audio_alignment_sim.py     # writes assets/audio-driven-lipsync/coarticulation_tradeoff.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "assets", "audio-driven-lipsync", "coarticulation_tradeoff.png")
LEAD_MS = 120          # mouth moves 120 ms before the sound
DUR = 10.0             # seconds per utterance
FEAT_HZ, FPS = 50, 25  # feature grid 20 ms, video frame 40 ms


# ---------------------------------------------------------------- 1. index arithmetic
def index_check():
    sr, hop, rf = 16000, 320, 400                  # Wav2Vec2 conv stack: stride 320, receptive field 400
    k, st = (10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)      # wav2vec2 conv feature encoder
    assert int(np.prod(st)) == hop
    r, j = 1, 1
    for ki, si in zip(k, st):
        r += (ki - 1) * j
        j *= si
    assert r == rf                                 # receptive field 400 samples = 25 ms
    n_wave = sr * 2                                # 2 s
    n_feat = (n_wave - rf) // hop + 1              # 2 s -> 99 frames
    assert n_feat == 99
    T = 1 + 4 * 12                                 # 49 video frames = 12 latent steps after the first one
    n_lat = (T - 1) // 4 + 1                       # causal 3D VAE: frame 0 alone, then 4 frames per latent
    assert n_lat == 13
    # latent j covers video frames [max(4j-3,0), 4j], i.e. 160 ms (40 ms for j=0), 6.25 Hz
    rows = []
    for j in (0, 1, 2, 12):
        f0, f1 = (0, 0) if j == 0 else (4 * j - 3, 4 * j)
        a0, a1 = 2 * f0, 2 * f1 + 1                # two 50 Hz features per 25 fps frame
        rows.append((j, f0, f1, a0, a1, a0 * 20, (a1 + 1) * 20))
        assert (a1 - a0 + 1) == (2 if j == 0 else 8)
    # Mimi: 24 kHz, hop 1920 -> 12.5 Hz; one video frame = 960 samples = half a token
    assert 24000 // 12.5 == 1920 and 24000 // FPS == 960
    tok_per_latent = 4 / FPS * 12.5
    assert tok_per_latent == 2.0
    # 25 Hz variant (hop 640 @16k) maps 1 token <-> 1 frame; 8-frame Muse chunk = 2 latents = 320 ms
    assert 8 / FPS == 0.32 and 8 // 4 == 2
    return n_feat, n_lat, rows


# ---------------------------------------------------------------- 2. synthetic speech
def make_utt(rng):
    """Return envelope (50 Hz, what the audio encoder sees) and mouth openness (25 fps, ground truth)."""
    ms = np.arange(int(DUR * 1000))
    env = np.zeros(ms.size)
    vowel_lead = np.zeros(ms.size)
    closure = np.zeros(ms.size)
    t = 400.0
    while t < DUR * 1000 - 600:
        if rng.random() < 0.18:                       # silence / listening gap
            t += rng.uniform(500, 1000)
            continue
        sig = rng.uniform(45, 85)
        amp = rng.uniform(0.6, 1.0)
        tv = t + 60                                   # vowel peak 60 ms after consonant
        env += amp * np.exp(-0.5 * ((ms - tv) / sig) ** 2)
        vowel_lead += amp * np.exp(-0.5 * ((ms - (tv - LEAD_MS)) / (sig + 25)) ** 2)   # mouth leads, slower
        if rng.random() < 0.5:                        # plosive: sharp transient, lips closed at the burst
            env += 0.9 * np.exp(-0.5 * ((ms - t) / 8) ** 2)
            closure += np.exp(-0.5 * ((ms - (t - LEAD_MS + 40)) / 35) ** 2)
        t += rng.uniform(180, 320)
    mouth = np.clip(vowel_lead - 0.6 * closure, 0, 1.2)
    env50 = env[: (ms.size // 20) * 20].reshape(-1, 20).mean(1) + rng.normal(0, 0.01, ms.size // 20)
    mouth25 = mouth[:: 1000 // FPS][: int(DUR * FPS)]
    return env50, mouth25


def windows(env50, n_frames, past, ahead, mode="taps"):
    """Feature matrix for frame k at 50 Hz index 2k + d, d in [-past, +ahead] (zero padded)."""
    pad = max(past, ahead) + 2
    e = np.pad(env50, (pad, pad))
    idx = (2 * np.arange(n_frames)[:, None] + np.arange(-past, ahead + 1)[None, :]) + pad
    X = e[idx]
    return X if mode == "taps" else X.mean(1, keepdims=True)


def fit_eval(train, test, past, ahead, mode="taps", shift=0, lam=1e-2):
    def feats(u, sh=0):
        env, m = u
        env = np.roll(env, sh)                        # A/V offset in 50 Hz steps
        X = windows(env, m.size, past, ahead, mode)
        return np.hstack([X, np.ones((X.shape[0], 1))]), m
    Xtr = np.vstack([feats(u)[0] for u in train])
    ytr = np.concatenate([u[1] for u in train])
    w = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
    Xte, yte = feats(test, shift)
    p = Xte @ w
    return p, yte, float(np.mean((p - yte) ** 2)), float(np.corrcoef(p, yte)[0, 1])


def kl_toy():
    """Fit one Gaussian q to a bimodal 'motion amplitude' distribution p (small-motion mode + large-motion mode)
    by minimising forward KL(p||q) vs reverse KL(q||p) on a grid.  Reverse KL (what DMD minimises) locks onto one mode."""
    x = np.linspace(-0.5, 1.8, 2301)
    dx = x[1] - x[0]
    g = lambda m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    p = 0.6 * g(0.15, 0.05) + 0.4 * g(0.85, 0.15)                 # narrow 'quiet' mode + wide 'expressive' mode
    best = {"forward": (1e9, 0, 0), "reverse": (1e9, 0, 0)}
    for m in np.linspace(0.0, 1.0, 101):
        for sd in np.linspace(0.03, 0.5, 48):
            q = g(m, sd) + 1e-300
            pp = p + 1e-300
            fwd = np.sum(pp * (np.log(pp) - np.log(q))) * dx
            rev = np.sum(q * (np.log(q) - np.log(pp))) * dx
            if fwd < best["forward"][0]:
                best["forward"] = (fwd, m, sd)
            if rev < best["reverse"][0]:
                best["reverse"] = (rev, m, sd)
    mean_p = float(np.sum(x * p) * dx)
    return mean_p, best


def main():
    n_feat, n_lat, rows = index_check()
    print(f"[index] 2 s @16 kHz -> {n_feat} Wav2Vec2 feats; 49 frames -> {n_lat} latent steps")
    print("  latent j | video frames | 50Hz feats | audio span (ms)")
    for j, f0, f1, a0, a1, t0, t1 in rows:
        print(f"  {j:8d} | {f0:3d}..{f1:3d}    | {a0:3d}..{a1:3d}   | {t0}..{t1}")

    rng = np.random.default_rng(0)
    train = [make_utt(rng) for _ in range(6)]
    test = make_utt(rng)

    past = 12                                          # 240 ms of history
    sweep = list(range(0, 21))                         # look-ahead 0..400 ms
    res = {b: fit_eval(train, test, past, b)[2:] for b in sweep}
    cfgs = {
        "(1) past only, 0 ms": dict(past=past, ahead=0),
        "(2) local, +160 ms": dict(past=past, ahead=8),
        "(3) long smooth, +-600 ms": dict(past=30, ahead=30, mode="mean"),
    }
    out = {k: fit_eval(train, test, **v) for k, v in cfgs.items()}
    lat = {"(1) past only, 0 ms": 0, "(2) local, +160 ms": 160, "(3) long smooth, +-600 ms": 600}
    print("\n[tradeoff] test utterance, mouth openness in [0,1.2]")
    print("  mapping                    | latency ms |   MSE  | corr")
    for k, (p, y, mse, c) in out.items():
        print(f"  {k:26s} | {lat[k]:10d} | {mse:.4f} | {c:.3f}")
    print("  look-ahead sweep (ms: MSE):", ", ".join(f"{b*20}:{res[b][0]:.4f}" for b in (0, 2, 4, 6, 8, 10, 12, 16, 20)))
    floor = min(res[b][0] for b in sweep)
    knee = min(b for b in sweep if res[b][0] <= 1.15 * floor)      # first look-ahead within 15% of the floor
    print(f"  knee (within 15% of best MSE {floor:.4f}): {knee*20} ms look-ahead (true anticipation = {LEAD_MS} ms)")

    print("\n[A/V offset] mapping (2) trained aligned, tested with shifted audio")
    off = {}
    for sh in (-4, -2, -1, 0, 1, 2, 4):
        mse, c = fit_eval(train, test, past, 8, shift=sh)[2:]
        off[sh] = (mse, c)
        print(f"  shift {sh*20:+4d} ms: MSE {mse:.4f}  corr {c:.3f}")

    mean_p, best = kl_toy()
    print(f"\n[reverse-KL toy] data mean amplitude {mean_p:.2f}")
    for k, (v, m, sd) in best.items():
        print(f"  {k:7s} KL fit: mean {m:.2f}, std {sd:.2f}  (KL {v:.3f})")
    assert best["reverse"][1] < 0.3 < best["forward"][1]

    # sanity: the story must hold
    m1, m2, m3 = (out[k][2] for k in cfgs)
    assert m2 < 0.5 * m1 and m2 < m3, "look-ahead window should clearly win"
    assert 100 <= knee * 20 <= 240
    assert off[0][0] < off[2][0] and off[0][0] < off[-2][0]

    # ---------------------------------------------------------------- plot
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    t = np.arange(test[1].size) / FPS
    sl = (t >= 1.0) & (t < 4.0)
    ax[0].plot(t[sl], np.interp(t[sl], np.arange(test[0].size) / FEAT_HZ, test[0]), color="#999", lw=1, label="audio envelope (50 Hz)")
    ax[0].plot(t[sl], test[1][sl], "k", lw=2, label="true mouth opening")
    for (k, (p, y, mse, c)), col in zip(out.items(), ("#c0392b", "#2f5d8a", "#3f7a4f")):
        ax[0].plot(t[sl], p[sl], color=col, lw=1.4, label=k)
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("normalized amplitude"); ax[0].set_title("(a) Mouth tracking", fontsize=11)
    ax[0].legend(fontsize=7, loc="upper right")
    xs = [b * 20 for b in sweep]
    ax[1].plot(xs, [res[b][0] for b in sweep], "-o", ms=3, color="#2f5d8a")
    for (k, v), col in zip(out.items(), ("#c0392b", "#2f5d8a", "#3f7a4f")):
        ax[1].scatter([lat[k]], [v[2]], s=90, color=col, zorder=5, label=k)
    ax[1].axvline(LEAD_MS, ls="--", color="#b5651d"); ax[1].text(LEAD_MS + 8, ax[1].get_ylim()[1] * 0.9, "true lead 120 ms", color="#b5651d", fontsize=8)
    ax[1].set_xlabel("look-ahead / added latency (ms)"); ax[1].set_ylabel("test MSE (lower is better)")
    ax[1].set_title("(b) Latency vs. tracking error", fontsize=11); ax[1].legend(fontsize=7)
    ax[2].plot([s * 20 for s in off], [off[s][0] for s in off], "-s", color="#6a4c93")
    ax[2].axvline(0, ls=":", color="#999")
    ax[2].set_xlabel("audio delay at test time (ms, + = late)"); ax[2].set_ylabel("test MSE")
    ax[2].set_title("(c) A/V offset sensitivity (mapping 2)", fontsize=11)
    for a in ax:
        a.grid(alpha=.25)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=140)
    print("\nsaved", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
