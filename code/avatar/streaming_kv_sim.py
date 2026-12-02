"""Toy CPU simulation of the two long-video failure modes of streaming (block-causal) avatar DiTs.

Part A -- RoPE position remapping (sink frame).
    We "train" the temporal-RoPE logit of a sink key so that, at training time, the sink sits
    10..40 latent frames *ahead* of the current chunk (AURA / LiveAvatar setup) and the local
    keys sit 0..1 frames behind. Then we roll out far beyond the training length with
      (A) no remap   : sink stays at absolute position 0, generated chunks keep growing;
      (B) remap      : sink is re-indexed every chunk so its offset stays inside 10..40
                       (Rolling RoPE; AURA re-indexes every 30 latents);
      (C) cap        : generated positions are clamped to the training range.
    We report how much attention mass the sink receives (softmax over sink / previous chunk /
    current chunk / a few content keys).

Part B -- clean KV cache vs noisy KV cache (History Corrupt).
    Static avatar details persist exactly in real video, so a predictor trained on a CLEAN cache
    learns "copy the cache" (a unit root). We fit the cache/sink mixing weights by least squares
    (inverse-variance fusion emerges from the regression, it is not hard-coded), then roll out
    with a small per-chunk generation error. Compare clean cache, noisy cache (sigma=0.5),
    and sink-only.

Everything is numpy, CPU only, a few seconds. This is a mechanism toy, NOT a reproduction of any paper.
Run:  python code/avatar/streaming_kv_sim.py   ->  assets/realtime-avatar-open-arch/kv_drift_sim.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# --------------------------------------------------------------------------- Part A
# Wan2.1 head_dim=128; the temporal axis gets 44 dims = 22 rotary pairs, theta = 10000
OMEGA = 10000.0 ** (-np.arange(22) / 22.0)          # rad per latent frame, shape (22,)


def feats(delta):
    """Real features of RoPE logit: logit(delta) = sum_k a_k cos(w_k d) + b_k sin(w_k d)."""
    d = np.asarray(delta, dtype=np.float64)[..., None]
    return np.concatenate([np.cos(d * OMEGA), np.sin(d * OMEGA)], axis=-1)      # (..., 44)


def fit_logit(deltas, target, lam=1e-3):
    X = feats(deltas)
    w = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ np.full(len(deltas), target))
    return w


# key_pos - query_pos during training: sink is 10..40 frames AHEAD, local chunks 0 / -1
W_SINK = fit_logit(np.arange(10, 41), 3.0)
W_LOC = fit_logit(np.array([-1, 0]), 3.0)
N_CONTENT = 6                                        # other keys with logit 0 (bulk of the context)


def sink_mass(delta_sink, delta_loc=(-1, 0)):
    ls = feats(delta_sink) @ W_SINK
    ll = np.broadcast_to(np.array([feats(d) @ W_LOC for d in delta_loc]), ls.shape + (len(delta_loc),))
    z = np.concatenate([ls[..., None], ll, np.zeros(ls.shape + (N_CONTENT,))], axis=-1)
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    return p[..., 0] / p.sum(-1)


N_ROLL = 2400                                         # latent frames; 16 fps / 4x temporal VAE -> 4 latents/s -> 10 min
n = np.arange(N_ROLL)
T_TRAIN = 20                                          # AURA-1.3B trains on 20 latent frames
# (A) no remap: sink at absolute 0, query at n  ->  delta = 0 - n
m_abs = sink_mass(-n.astype(float))
# (B) remap: delta cycles 40 -> 10 every 30 latents (AURA), always in the trained 10..40
delta_b = 40.0 - (n % 30)
m_remap = sink_mass(delta_b)
# (C) cap: clamp generated position to <= T_TRAIN, sink fixed at 0+25 ahead of the clamped position
m_cap = sink_mass(np.full(N_ROLL, 25.0))
m_train = sink_mass(np.linspace(10, 40, 31))


def stat(m):
    return dict(mean=float(m.mean()), std=float(m.std()), min=float(m.min()), max=float(m.max()))


A = {"train": stat(m_train), "abs": stat(m_abs), "remap": stat(m_remap), "cap": stat(m_cap)}
bad = float(np.mean(np.abs(m_abs[T_TRAIN:] - m_train.mean()) > 0.5 * m_train.mean()))
logit_train = feats(np.arange(10, 41)) @ W_SINK

# --------------------------------------------------------------------------- Part B
D = 256            # feature dimension of the "appearance detail" of a chunk
SIG_S = 0.30       # reference frame mismatch to the model's own generation manifold (per-dim std)
S_GEN = 0.05       # per-chunk generation error of the model (per-dim std), identical in all variants
N_STEP = 2000
N_SEED = 8


def fit_mix(sigma):
    """Least squares for d ~ w_c * (d + sigma*xi) + w_s * (d + eta_s); returns (w_c, w_s)."""
    m = 20000
    d = rng.normal(size=m)
    c = d + sigma * rng.normal(size=m)
    s = d + SIG_S * rng.normal(size=m)
    X = np.stack([c, s], 1)
    w, *_ = np.linalg.lstsq(X, d, rcond=None)
    return w


def rollout(sigma_train, sigma_cache, force_w=None):
    w_c, w_s = fit_mix(sigma_train) if force_w is None else force_w
    errs = np.zeros((N_SEED, N_STEP))
    for sd in range(N_SEED):
        r = np.random.default_rng(100 + sd)
        d = r.normal(size=D)                         # true static detail
        s = d + SIG_S * r.normal(size=D)             # sink = reference with fixed mismatch
        x = d.copy()                                 # first chunk is perfect; only later chunks drift
        for t in range(N_STEP):
            c = x + sigma_cache * r.normal(size=D)   # what the next chunk reads from the cache
            x = w_c * c + w_s * s + S_GEN * r.normal(size=D)
            errs[sd, t] = np.sqrt(np.mean((x - d) ** 2))
    return errs.mean(0), (w_c, w_s)


e_clean, w_clean = rollout(0.0, 0.0)
e_noisy, w_noisy = rollout(0.5, 0.5)
e_sink, w_sink = rollout(0.0, 0.0, force_w=(0.0, 1.0))
B = {"clean": (w_clean, e_clean), "noisy": (w_noisy, e_noisy), "sink_only": (w_sink, e_sink)}

# --------------------------------------------------------------------------- report
print("== Part A: sink attention mass (softmax over sink, 2 local, %d content keys) ==" % N_CONTENT)
for k, v in A.items():
    print("  %-6s mean=%.3f std=%.3f min=%.3f max=%.3f" % (k, v["mean"], v["std"], v["min"], v["max"]))
print("  no-remap: fraction of frames n>=%d with |mass - trained| > 50%% of trained = %.2f" % (T_TRAIN, bad))
print("  hand check: slowest rotary freq w=%.2e rad/frame; phase at delta=40: %.4f rad, at delta=1200: %.3f rad"
      % (OMEGA[-1], OMEGA[-1] * 40, OMEGA[-1] * 1200))
print("== Part B: fitted weights (w_c on cache, w_s on sink) and RMS error vs truth ==")
for k, (w, e) in B.items():
    print("  %-9s w_c=%.3f w_s=%.3f  rmse@10=%.3f @100=%.3f @500=%.3f @2000=%.3f"
          % (k, w[0], w[1], e[9], e[99], e[499], e[-1]))

# sanity checks
assert A["remap"]["std"] < 0.02, "remapped sink mass should be nearly constant"
assert A["abs"]["std"] > 3 * A["remap"]["std"] + 1e-3, "no-remap sink mass should fluctuate much more"
assert B["clean"][1][-1] > 5 * B["noisy"][1][-1], "clean cache should drift far more than noisy cache"
assert B["noisy"][1][-1] < 2 * B["noisy"][1][499] + 1e-9, "noisy-cache error should be bounded"

# --------------------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
plt.rcParams.update({"font.size": 11})

dd = np.arange(-1200, 61)
ax[0].plot(dd, feats(dd) @ W_SINK, color="#6a4c93", lw=0.8)
ax[0].axvspan(10, 40, color="#3f7a4f", alpha=0.25, label="training range (sink 10-40 frames ahead)")
ax[0].axhline(3.0, color="#3f7a4f", ls=":", lw=1)
ax[0].set_xlabel("relative position  Δ = pos(sink) − pos(query)  [latent frames]")
ax[0].set_ylabel("sink attention logit")
ax[0].set_title("(a) Fitted logit is only constrained inside the training range")
ax[0].annotate("never seen in training:\nno-remap drifts to Δ = −n", xy=(-700, float((feats(np.array([-700.0])) @ W_SINK)[0])),
               xytext=(-1150, ax[0].get_ylim()[1] * 0.55), arrowprops=dict(arrowstyle="->"), fontsize=10)
ax[0].legend(loc="lower left", fontsize=9)

ax[1].axhline(m_train.mean(), color="#3f7a4f", ls=":", lw=1.2, label="trained value")
ax[1].plot(n, m_abs, color="#b5651d", lw=0.9, label="no remap (sink fixed at 0)")
ax[1].plot(n, m_remap, color="#2f5d8a", lw=1.2, label="remap (Δ cycles 40→10 every 30)")
ax[1].plot(n, m_cap, color="#6a4c93", lw=1.2, ls="--", label="cap positions to training range")
ax[1].axvline(T_TRAIN, color="grey", ls="--", lw=0.8)
ax[1].text(T_TRAIN + 20, 0.02, "train length\n(20 latents)", fontsize=9, color="grey")
ax[1].set_xlabel("generated latent frame index n  (4 latents/s: 2400 = 10 min)")
ax[1].set_ylabel("attention mass on sink")
ax[1].set_title("(b) Sink attention mass during rollout")
ax[1].legend(fontsize=9)

t = np.arange(1, N_STEP + 1)
ax[2].plot(t, e_clean, color="#b5651d", lw=1.5, label="clean KV cache (w_c=%.2f)" % w_clean[0])
ax[2].plot(t, e_noisy, color="#2f5d8a", lw=1.5, label="noisy KV cache σ=0.5 (w_c=%.2f)" % w_noisy[0])
ax[2].plot(t, e_sink, color="#6a4c93", lw=1.2, ls="--", label="sink only (bias = reference mismatch)")
ax[2].set_yscale("log")
ax[2].set_xlabel("chunk index")
ax[2].set_ylabel("RMS error of appearance detail")
ax[2].set_title("(c) Error accumulation: clean vs noisy history")
ax[2].legend(fontsize=9)

fig.suptitle("Toy simulation: rolling KV cache + sink + RoPE remap (mechanism only, not a paper reproduction)", y=1.02)
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "realtime-avatar-open-arch", "kv_drift_sim.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=140, bbox_inches="tight")
print("saved", os.path.abspath(out))
