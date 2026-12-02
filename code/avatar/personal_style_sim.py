"""CPU toy experiment for the personal-avatar fine-tuning post (numpy + matplotlib only, ~10-20 s).

A synthetic "population" maps a phoneme stream to 24 motion channels (12 mouth, 8 expression, 4 head).
One synthetic *person* deviates from it in three dynamic habits:
  (1) bigger mouth opening (amplitude gain on the mouth channels),
  (2) earlier co-articulation (the mouth moves 1 frame earlier than the population),
  (3) nods on stressed syllables (head channels respond to a stress flag),
plus a few phoneme-specific quirks that are NOT shared across phonemes.

  generic model   : W0 (the population mean map, what a zero-shot model knows)
  personal model  : W0 + B A   (LoRA, rank r), or W0 + dW (full fine-tuning), trained on T seconds of the
                    person's data with Adam; the pretrained W0 stays frozen.

Metrics (noise-free targets, normalised so that the generic model scores 1.0):
  in-person error      : held-out utterances, phonemes seen in training
  unseen-phoneme error : frames whose centre phoneme never appears in the person's training data

    python code/avatar/personal_style_sim.py   # writes assets/personal-avatar-finetuning/personal_lora_tradeoff.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "assets", "personal-avatar-finetuning", "personal_lora_tradeoff.png")

FPS = 25
P, E, WIN, OFF0 = 20, 6, 8, 2          # phonemes, articulatory dims, window length, offset of the "current" frame
C_MOUTH, C_EXPR, C_HEAD = 12, 8, 4
C = C_MOUTH + C_EXPR + C_HEAD
D = P * WIN + E * WIN + WIN            # one-hot window + articulatory window + stress window
UNSEEN = [16, 17, 18, 19]              # phonemes never present in the person's training data
NOISE = 1.0                            # observation noise std on the person's training targets
SEEDS = (0, 1, 2)
DURS = (10, 60, 600)                   # seconds of person data
RANKS = (1, 4, 16)

world = np.random.default_rng(1234)
EMB = world.normal(size=(P, E)) / np.sqrt(E)
ZIPF = 1.0 / np.arange(1, P + 1) ** 0.9


def make_speech(T, rng, allowed):
    """Return per-frame phoneme ids and stress flags for ~T seconds."""
    n = int(T * FPS)
    p = ZIPF[allowed] / ZIPF[allowed].sum()
    ph, st = [], []
    while len(ph) < n:
        d = int(rng.integers(3, 7))
        ph += [int(rng.choice(allowed, p=p))] * d
        st += [float(rng.random() < 0.25)] * d
    return np.array(ph[:n]), np.array(st[:n])


def features(ph, st):
    n = len(ph)
    X = np.zeros((n, D))
    for j in range(WIN):                          # window offset j -> frame t + j - OFF0
        idx = np.clip(np.arange(n) + j - OFF0, 0, n - 1)
        X[np.arange(n), j * P + ph[idx]] = 1.0
        X[:, P * WIN + j * E: P * WIN + (j + 1) * E] = EMB[ph[idx]]
        X[:, P * WIN + E * WIN + j] = st[idx]
    return X


def build_maps():
    """Population map W0 (C x D) and the person's true map W_star = W0 + habit + quirks."""
    r = np.random.default_rng(7)
    W0 = np.zeros((C, D))
    peak = np.exp(-0.5 * ((np.arange(WIN) - OFF0 - 1) / 1.2) ** 2)          # population looks ~1 frame ahead
    for c in range(C):
        mix = r.normal(size=E)
        for j in range(WIN):
            W0[c, P * WIN + j * E: P * WIN + (j + 1) * E] = peak[j] * mix
    W0[:, :P * WIN] = 0.15 * r.normal(size=(C, P * WIN))                       # phoneme-specific part (population)
    W0[C_MOUTH + C_EXPR:, P * WIN + E * WIN:] = 0.05 * r.normal(size=(C_HEAD, WIN))  # head: tiny stress response
    Wp = W0.copy()
    emb = slice(P * WIN, P * WIN + E * WIN)
    # (1) mouth amplitude gain
    Wp[:C_MOUTH, emb] *= 1.4
    # (2) earlier coarticulation: shift the mouth window by one frame to the past
    blk = Wp[:C_MOUTH, emb].reshape(C_MOUTH, WIN, E)
    Wp[:C_MOUTH, emb] = np.roll(blk, -1, axis=1).reshape(C_MOUTH, -1)
    # (3) nod on stress
    nod = np.exp(-0.5 * ((np.arange(WIN) - OFF0) / 1.5) ** 2)
    Wp[C_MOUTH + C_EXPR:, P * WIN + E * WIN:] += 2.5 * r.normal(size=(C_HEAD, 1)).__abs__() * nod[None, :]
    habit = Wp - W0
    # phoneme-specific quirks on the seen phonemes only (cannot transfer to unseen phonemes)
    quirk = np.zeros_like(W0)
    seen = [p for p in range(P) if p not in UNSEEN]
    for p in seen:
        for j in range(WIN):
            quirk[:, j * P + p] = 0.12 * r.normal(size=C)
    return W0, W0 + habit + quirk, habit


def style_error(W, W0, Ws, X):
    """||(W-Ws)x||^2 / ||(W0-Ws)x||^2 over the given frames; generic model = 1."""
    num = np.sum(((X @ (W - Ws).T)) ** 2, axis=0)
    den = np.sum(((X @ (W0 - Ws).T)) ** 2, axis=0)
    return num, den


def train(X, Y, W0, r, steps=500, lr=0.02, bs=256, seed=0):
    """Adam on mean squared error.  r=None -> full fine-tuning of dW; else LoRA dW = B A (B=0 init)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    if r is None:
        params = {"dW": np.zeros((C, D))}
    else:
        params = {"B": np.zeros((C, r)), "A": rng.normal(size=(r, D)) / np.sqrt(D)}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(x) for k, x in params.items()}
    for t in range(1, steps + 1):
        idx = rng.integers(0, n, size=min(bs, n))
        xb, yb = X[idx], Y[idx]
        if r is None:
            dW = params["dW"]
        else:
            dW = params["B"] @ params["A"]
        res = xb @ (W0 + dW).T - yb                       # (b, C)
        gW = res.T @ xb * (2.0 / len(idx))                # dL/dW  (C, D)
        g = {"dW": gW} if r is None else {"B": gW @ params["A"].T, "A": params["B"].T @ gW}
        for k in params:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            params[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    return W0 + (params["dW"] if r is None else params["B"] @ params["A"])


def main():
    W0, Ws, habit = build_maps()
    s = np.linalg.svd(habit, compute_uv=False)
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    print(f"habit dW singular-value energy: top-1 {e[0]:.2f}, top-4 {e[3]:.2f}, top-8 {e[7]:.2f}, top-16 {e[15]:.2f}")

    seen = [p for p in range(P) if p not in UNSEEN]
    tr = np.random.default_rng(99)
    # fixed test sets: seen phonemes / unseen phonemes (centre frames only)
    ph, st = make_speech(120, tr, np.array(seen))
    Xs = features(ph, st)
    ph_u, st_u = make_speech(120, tr, np.arange(P))
    Xu_all = features(ph_u, st_u)
    Xu = Xu_all[np.isin(ph_u, UNSEEN)]

    names = [f"LoRA r={r}" for r in RANKS] + ["full FT"]
    res_in = {n: [] for n in names}
    res_un = {n: [] for n in names}
    groups = {}
    for T in DURS:
        acc_in = {n: [] for n in names}
        acc_un = {n: [] for n in names}
        for sd in SEEDS:
            rng = np.random.default_rng(1000 * sd + T)
            ph_t, st_t = make_speech(T, rng, np.array(seen))
            X = features(ph_t, st_t)
            Y = X @ Ws.T + NOISE * rng.normal(size=(len(X), C))
            for n, r in zip(names, list(RANKS) + [None]):
                W = train(X, Y, W0, r, seed=sd)
                a, b = style_error(W, W0, Ws, Xs)
                acc_in[n].append(a.sum() / b.sum())
                a2, b2 = style_error(W, W0, Ws, Xu)
                acc_un[n].append(a2.sum() / b2.sum())
                if T == 60 and sd == 0 and n in ("LoRA r=4",):
                    groups = {
                        "mouth": (a[:C_MOUTH].sum() / b[:C_MOUTH].sum(), a2[:C_MOUTH].sum() / b2[:C_MOUTH].sum()),
                        "expression": (a[C_MOUTH:C_MOUTH + C_EXPR].sum() / b[C_MOUTH:C_MOUTH + C_EXPR].sum(),
                                       a2[C_MOUTH:C_MOUTH + C_EXPR].sum() / b2[C_MOUTH:C_MOUTH + C_EXPR].sum()),
                        "head": (a[-C_HEAD:].sum() / b[-C_HEAD:].sum(), a2[-C_HEAD:].sum() / b2[-C_HEAD:].sum()),
                    }
        for n in names:
            res_in[n].append((np.mean(acc_in[n]), np.std(acc_in[n])))
            res_un[n].append((np.mean(acc_un[n]), np.std(acc_un[n])))
        print(f"T={T:4d}s  " + "  ".join(f"{n}: in {res_in[n][-1][0]:.3f} / unseen {res_un[n][-1][0]:.3f}" for n in names))
    print("per-channel-group error, LoRA r=4, T=60 s (in-person / unseen phoneme; generic = 1.0):")
    for k, (a, b) in groups.items():
        print(f"  {k:10s} {a:.3f} / {b:.3f}")

    # ---------------------------------------------------------------- plot
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    cols = {"LoRA r=1": "#2f5d8a", "LoRA r=4": "#3f7a4f", "LoRA r=16": "#b5651d", "full FT": "#b3402f"}
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for a_, res, title in ((ax[0], res_in, "In-person style error\n(held-out speech, seen phonemes)"),
                           (ax[1], res_un, "Unseen-phoneme error\n(phonemes absent from training data)")):
        a_.axhline(1.0, color="#667085", ls="--", lw=1.2)
        a_.text(DURS[0], 1.03, "generic zero-shot model = 1.0", fontsize=8.5, color="#667085", va="bottom")
        for n in names:
            mu = np.array([m for m, _ in res[n]])
            sdv = np.array([s_ for _, s_ in res[n]])
            a_.errorbar(DURS, mu, yerr=sdv, marker="o", lw=1.8, capsize=3, color=cols[n], label=n)
        a_.set_xscale("log")
        a_.set_xticks(DURS)
        a_.set_xticklabels([f"{d}s" for d in DURS])
        a_.set_xlabel("Amount of personal video (log scale)")
        a_.set_title(title, fontsize=10.5)
        a_.grid(alpha=0.25)
    ax[0].set_ylabel("Normalised style error (lower is better)")
    ax[0].set_ylim(0, 1.25)
    ax[1].legend(loc="upper right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print("saved", os.path.relpath(OUT))

    # ---------------------------------------------------------------- sanity checks
    for n in names:
        assert res_in[n][-1][0] < res_in[n][0][0] + 1e-6 or n == "full FT"
    assert res_in["LoRA r=4"][-1][0] < 1.0
    print("OK")


if __name__ == "__main__":
    main()
