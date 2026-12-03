"""Discrete-event queue simulation of an end-to-end streaming avatar chatbot (CPU only, seconds).

Pipeline per utterance:
    user stops talking -> endpoint detection (VAD + semantic turn) -> LLM first token
    -> streaming TTS (audio chunks, faster than real time) -> Avatar DiT (one 320 ms chunk
    per job) -> causal VAE decode -> [encode -> network -> jitter buffer -> decode] -> playout.

Resources (DiT GPU stream, VAE GPU stream) are single servers with FIFO queues; a chunk's
timestamps are produced by an event-driven loop (heapq), so "serial DiT+VAE" (one shared
stream) and "async DiT || VAE" (two streams) differ only in which resource a job occupies.

Three deployments:
    local   : a 16GB consumer GPU renders on the same machine (no encode, no network)
    city    : same-city server, RTT 20 ms, small jitter, NVENC + WebRTC
    cross   : cross-region server, RTT 80 ms, larger jitter + occasional spikes

IMPORTANT: every constant below is an ASSUMPTION chosen to be plausible, not a measurement
of any specific GPU or product. The point is the *structure* (what adds, what overlaps,
what causes deadline misses), not the absolute numbers. Re-run with your own measured
numbers (swap the DEPLOY / stage tables) to get a budget for your own system.

Run:  /Users/chaowang/Develop/venv_aas/bin/python code/avatar/pipeline_latency_sim.py
Out:  assets/realtime-avatar-system/e2e_latency_sim.png
"""
import heapq
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHUNK_MS = 320.0      # one avatar chunk = 8 frames @ 25 fps = 320 ms of media (deadline budget)
N_CHUNKS = 8          # chunks per utterance (2.56 s of speech)
N_TRIALS = 3000
rng = np.random.default_rng(0)

# ---- conversation side (same for every deployment; assumptions) -------------------------
VAD_MEAN, VAD_SIG = 220.0, 0.30        # endpoint decision after user stops (lognormal, ms)
LLM_MEAN, LLM_SIG = 260.0, 0.35        # LLM API first token
TTS_MEAN, TTS_SIG = 140.0, 0.30        # TTS first audio chunk
TTS_RTF = 0.3                          # TTS makes 1 s of audio in 0.3 s -> next chunks arrive early

# ---- render side (ASSUMED per-chunk times, ms, 4-step student, FP8-ish) --------------------
# share = mean extra queueing wait on the DiT stream, in units of dit time (server shared with other
# sessions at ~50% utilisation, M/D/1-like); local GPU is dedicated to this one avatar (share=0).
DEPLOY = {
    "Local 16GB GPU":        dict(dit=225, vae=90, enc=0,  half_rtt=0,  jit=0.0, sp=0.0,  spm=0,   jbuf=16, dec=5, share=0.0),
    "Server, same city\n(RTT 20 ms)": dict(dit=130, vae=50, enc=15, half_rtt=10, jit=3.0, sp=0.01, spm=40,  jbuf=40, dec=12, share=0.5),
    "Server, cross region\n(RTT 80 ms + jitter)": dict(dit=130, vae=50, enc=15, half_rtt=40, jit=12.0, sp=0.08, spm=400, jbuf=50, dec=15, share=0.5),
}
COMPUTE_SIG = 0.10                      # lognormal sigma of per-chunk compute time
LISTEN_ONSET_MS = 80.0                  # barge-in: voice onset detection with AEC (assumed)
STEP_MS = 40.0                          # abort granularity: one denoising step (assumed)


def lognorm(mean, sig, size=None):
    mu = np.log(mean) - 0.5 * sig ** 2
    return rng.lognormal(mu, sig, size)


def simulate_trial(p, async_vae):
    """Event-driven timeline of one utterance. Time 0 = user stops talking."""
    t_vad = lognorm(VAD_MEAN, VAD_SIG)
    t_llm = lognorm(LLM_MEAN, LLM_SIG)
    t_tts = lognorm(TTS_MEAN, TTS_SIG)
    audio_ready = [t_vad + t_llm + t_tts + k * CHUNK_MS * TTS_RTF for k in range(N_CHUNKS)]

    # event queue: (time, seq, kind, chunk). Kinds: audio (chunk k audio ready), stream_free
    # (DiT stream becomes idle), dit_done, vae_done.
    ev, seq = [], 0
    for k, a in enumerate(audio_ready):
        heapq.heappush(ev, (a, seq, "audio", k)); seq += 1
    pending = []            # chunks whose audio is ready, waiting for the DiT stream
    dit_busy = False
    vae_free = 0.0          # async mode: separate VAE stream (FIFO)
    arrive = [None] * N_CHUNKS

    def try_start(t):
        nonlocal dit_busy, seq
        if dit_busy or not pending:
            return
        k = pending.pop(0)
        dit_busy = True
        wait = rng.exponential(p["share"] * p["dit"]) if p["share"] > 0 else 0.0
        done = t + wait + lognorm(p["dit"], COMPUTE_SIG)
        heapq.heappush(ev, (done, seq, "dit_done", k)); seq += 1

    while ev:
        t, _, kind, k = heapq.heappop(ev)
        if kind == "audio":
            pending.append(k); try_start(t)
        elif kind == "dit_done":
            dur = lognorm(p["vae"], COMPUTE_SIG)
            if async_vae:
                dit_busy = False                      # DiT may start the next chunk now
                start = max(t, vae_free)
                vae_free = start + dur
                heapq.heappush(ev, (vae_free, seq, "vae_done", k)); seq += 1
                try_start(t)
            else:
                # serial: decode on the same stream, DiT stays blocked until VAE finishes
                heapq.heappush(ev, (t + dur, seq, "vae_done", k)); seq += 1
        elif kind == "vae_done":
            if not async_vae:
                dit_busy = False
                try_start(t)
            net = p["half_rtt"]
            if p["half_rtt"] > 0:
                net += rng.exponential(p["jit"])
                if rng.random() < p["sp"]:
                    net += rng.uniform(0.5, 1.0) * p["spm"]
            arrive[k] = t + p["enc"] + net + p["dec"]
    play0 = arrive[0] + p["jbuf"]
    ttff = play0
    deadlines = play0 + np.arange(N_CHUNKS) * CHUNK_MS
    missed = np.array(arrive[1:]) > deadlines[1:]
    return ttff, missed.mean(), t_vad, t_llm, t_tts


def run(p, async_vae):
    out = np.array([simulate_trial(p, async_vae) for _ in range(N_TRIALS)])
    return out  # columns: ttff, miss_rate, vad, llm, tts


def barge_in(p, engineered):
    """Time (ms) from user voice onset to (a) mouth+audio stop, (b) first listening frame.
    Naive: wait until already-generated media drains (queue depth ~ 1-3 chunks + jbuf).
    Engineered: client-side VAD+AEC mutes/flushes locally; server aborts DiT at a step boundary."""
    res_stop, res_listen = [], []
    for _ in range(N_TRIALS):
        det = lognorm(LISTEN_ONSET_MS, 0.25)
        if engineered:
            stop = det + 10.0 + p["jbuf"] * 0.0     # local flush of player + jitter buffer
            # server: signal over data channel (half RTT), abort at step boundary,
            # render one short "listening" chunk, send it back
            abort = rng.uniform(0, STEP_MS)
            listen = det + p["half_rtt"] + abort + 0.5 * p["dit"] + p["vae"] * 0.5 \
                + p["enc"] + p["half_rtt"] + p["jbuf"] + p["dec"]
        else:
            queued = rng.integers(1, 4) * CHUNK_MS * 0.5   # un-played media already in pipe
            stop = det + p["half_rtt"] + queued + p["jbuf"] + p["dec"]
            listen = stop + p["dit"] + p["vae"]
        res_stop.append(stop); res_listen.append(listen)
    return np.mean(res_stop), np.mean(res_listen)


def main():
    names = list(DEPLOY)
    results = {}
    for n in names:
        for mode in ("serial", "async"):
            results[(n, mode)] = run(DEPLOY[n], mode == "async")

    print("=" * 96)
    print("Assumed constants: VAD %.0f ms, LLM-first-token %.0f ms, TTS-first-chunk %.0f ms; chunk budget %.0f ms" % (
        VAD_MEAN, LLM_MEAN, TTS_MEAN, CHUNK_MS))
    print("%-34s %-7s %8s %8s %8s %12s %12s" % ("deployment", "mode", "TTFF p50", "TTFF p95", "mean", "miss rate", "P95 stall"))
    for n in names:
        for mode in ("serial", "async"):
            r = results[(n, mode)]
            print("%-34s %-7s %8.0f %8.0f %8.0f %11.2f%% %11.1f%%" % (
                n.replace("\n", " "), mode, np.percentile(r[:, 0], 50), np.percentile(r[:, 0], 95),
                r[:, 0].mean(), 100 * r[:, 1].mean(), 100 * np.percentile(r[:, 1], 95)))
    print("-" * 96)
    bi = {}
    for n in names:
        bi[n] = (barge_in(DEPLOY[n], False), barge_in(DEPLOY[n], True))
        (ns, nl), (es, el) = bi[n]
        print("barge-in %-34s naive: stop %4.0f ms / listen %4.0f ms | engineered: stop %4.0f ms / listen %4.0f ms" % (
            n.replace("\n", " "), ns, nl, es, el))
    print("=" * 96)

    # ---- figure ---------------------------------------------------------------------------
    cols = {"Local 16GB GPU": "#3f7a4f", names[1]: "#2f5d8a", names[2]: "#b3402f"}
    short = ["Local\n16GB GPU", "Server\nsame city", "Server\ncross region"]
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.4), constrained_layout=True)

    a = ax[0, 0]
    for n, s in zip(names, short):
        r = results[(n, "async")][:, 0]
        xs = np.sort(r)
        a.plot(xs, np.arange(len(xs)) / len(xs), color=cols[n], lw=2, label=s.replace("\n", " "))
    a.set_xlabel("TTFF: user stops talking -> first frame (ms)")
    a.set_ylabel("CDF")
    a.set_title("(a) Time to first frame (async DiT||VAE)")
    a.legend(loc="lower right"); a.grid(alpha=.3)

    a = ax[0, 1]
    base = {k: np.mean(results[(names[0], "async")][:, c]) for k, c in (("vad", 2), ("llm", 3), ("tts", 4))}
    w = 0.55
    for i, (n, s) in enumerate(zip(names, short)):
        p = DEPLOY[n]
        r = results[(n, "async")]
        vad, llm, tts = r[:, 2].mean(), r[:, 3].mean(), r[:, 4].mean()
        render = p["dit"] + p["vae"]
        remote = p["enc"] + p["half_rtt"] + p["jit"] + p["dec"] + p["jbuf"]
        bottom = 0
        for val, c, lab in ((vad, "#b8c2cc", "VAD / turn end"), (llm, "#8fb0cf", "LLM first token"),
                            (tts, "#c9b6e0", "TTS first chunk"), (render, "#e8c79a", "DiT + VAE chunk"),
                            (remote, "#e6a29a", "encode + net + jitter buf + decode")):
            a.bar(i, val, w, bottom=bottom, color=c, edgecolor="#333", lw=.6, label=lab if i == 0 else None)
            bottom += val
        a.text(i, bottom + 12, "%.0f ms" % bottom, ha="center", fontsize=9)
    a.set_xticks(range(3)); a.set_xticklabels(short)
    a.set_ylabel("mean ms"); a.set_title("(b) TTFF budget breakdown (mean)")
    a.legend(fontsize=7.5, loc="upper left"); a.grid(alpha=.3, axis="y"); a.set_ylim(0, 1400)

    a = ax[1, 0]
    x = np.arange(3); w = 0.36
    ser = [100 * np.percentile(results[(n, "serial")][:, 1], 95) for n in names]
    asy = [100 * np.percentile(results[(n, "async")][:, 1], 95) for n in names]
    b1 = a.bar(x - w / 2, ser, w, color="#b5651d", label="serial DiT+VAE")
    b2 = a.bar(x + w / 2, asy, w, color="#2f5d8a", label="async DiT || VAE")
    for b in list(b1) + list(b2):
        a.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, "%.0f%%" % b.get_height(), ha="center", fontsize=9)
    a.set_xticks(x); a.set_xticklabels(short)
    a.set_ylabel("P95 per-utterance deadline-miss rate (%)")
    a.set_title("(c) Stutter: chunks arriving after 320 ms playout slot")
    a.legend(); a.grid(alpha=.3, axis="y")

    a = ax[1, 1]
    w = 0.2
    labels = ["naive: stop", "naive: listen frames", "engineered: stop", "engineered: listen frames"]
    colset = ["#e6a29a", "#b3402f", "#a9d3b2", "#3f7a4f"]
    for j in range(4):
        vals = []
        for n in names:
            (ns, nl), (es, el) = bi[n]
            vals.append([ns, nl, es, el][j])
        a.bar(x + (j - 1.5) * w, vals, w, color=colset[j], label=labels[j])
    a.axhspan(150, 250, color="#3f7a4f", alpha=.12)
    a.text(-0.45, 200, "target 150-250 ms", fontsize=8, va="center", ha="left")
    a.set_xticks(x); a.set_xticklabels(short)
    a.set_ylabel("ms from voice onset"); a.set_title("(d) Barge-in response")
    a.set_ylim(0, 950); a.legend(fontsize=7.5, loc="upper right", ncol=2); a.grid(alpha=.3, axis="y")

    fig.suptitle("End-to-end streaming avatar simulation (all stage times are assumptions, see script)", fontsize=11)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = os.path.join(root, "assets", "realtime-avatar-system", "e2e_latency_sim.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
