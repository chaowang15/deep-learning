"""Audio basics for the audio-driven lip-sync post (numpy + matplotlib, ~1 s on CPU; torch only for a check).

1. Synthesize ~1 s of a speech-like signal at 16 kHz: a ~120 Hz glottal pulse train passed through three
   time-varying formant resonators (/a/ -> glide -> /i/, a short /a/ at the end) plus a high-passed noise
   burst that mimics the fricative /s/.
2. numpy log-mel: framing (25 ms Hann window, 10 ms hop) -> rFFT -> power -> 80-band mel filterbank -> log.
3. Checks (assert): frame-count formula, every mel filter non-empty, numpy STFT == torch.stft.
4. Figure: waveform / linear-frequency log spectrogram / 80-band log-mel.

    python code/avatar/audio_basics_figs.py     # writes assets/audio-driven-lipsync/audio-basics.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "assets", "audio-driven-lipsync", "audio-basics.png")
SR = 16000
N_FFT, WIN, HOP, N_MELS = 400, 400, 160, 80      # 25 ms window, 10 ms hop, 80 mel bands (Whisper-like)


# ---------------------------------------------------------------- 1. synthetic speech-like signal
def resonator(x, f, bw, sr=SR):
    """Second-order IIR resonator (unity DC gain) with per-sample centre frequency f[n] and bandwidth bw (Hz)."""
    r = np.exp(-np.pi * bw / sr)
    a1 = 2 * r * np.cos(2 * np.pi * f / sr)
    a2 = -r * r
    g = 1 - a1 - a2
    y = np.zeros_like(x)
    y1 = y2 = 0.0
    for n in range(len(x)):
        y0 = g[n] * x[n] + a1[n] * y1 + a2 * y2
        y[n] = y0
        y2, y1 = y1, y0
    return y


def synth(sr=SR, dur=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(sr * dur)
    t = np.arange(n) / sr
    # glottal source: impulse train with F0 gliding 125 -> 110 Hz
    f0 = 125 - 15 * t / dur
    phase = np.cumsum(f0 / sr)
    src = np.zeros(n)
    src[np.nonzero(np.diff(np.floor(phase), prepend=0))[0]] = 1.0
    for n_ in range(1, n):                                      # mild one-pole low-pass: glottal roll-off
        src[n_] += 0.5 * src[n_ - 1]

    # formant tracks (Hz): /a/ (700, 1200, 2600) -> /i/ (300, 2300, 3000), then /a/ again
    keys_t = np.array([0.00, 0.30, 0.45, 0.62, 0.84, 1.00])
    F = np.array([[700, 1200, 2600], [700, 1200, 2600], [300, 2300, 3000],
                  [300, 2300, 3000], [700, 1200, 2600], [700, 1200, 2600]], float)
    voiced = src
    for k, bw in enumerate((80, 100, 150)):                     # cascade (serial) formant filter
        voiced = resonator(voiced, np.interp(t, keys_t, F[:, k]), bw)
    voiced = np.diff(voiced, prepend=0.0)                       # lip radiation: +6 dB/oct

    def env(t0, t1, ramp=0.02):
        return np.clip(np.minimum((t - t0) / ramp, (t1 - t) / ramp), 0, 1)

    v_env = env(0.08, 0.62) + env(0.84, 0.98)
    # fricative /s/: white noise high-passed by first differencing twice, energy mostly 4-8 kHz
    noise = np.diff(rng.standard_normal(n + 2), n=2)
    s_env = env(0.68, 0.81, ramp=0.015)
    x = voiced * v_env / np.abs(voiced).max() + 0.08 * noise * s_env
    x = x + 0.002 * rng.standard_normal(n)                      # small noise floor
    return (0.9 * x / np.abs(x).max()).astype(np.float32)       # mono, normalized to [-1, 1]


# ---------------------------------------------------------------- 2. numpy STFT / mel
def hann(win):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)    # periodic Hann, same as torch.hann_window


def stft_power(x, n_fft=N_FFT, hop=HOP, center=True):
    if center:
        x = np.pad(x, n_fft // 2, mode="reflect")
    T = (len(x) - n_fft) // hop + 1
    idx = np.arange(n_fft)[None, :] + hop * np.arange(T)[:, None]  # (T, n_fft)
    frames = x[idx] * hann(n_fft)
    spec = np.fft.rfft(frames, axis=-1)                            # (T, n_fft // 2 + 1)
    return np.abs(spec) ** 2


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=0.0, fmax=None):
    fmax = fmax or sr / 2
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)                 # centre frequency of each rFFT bin
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up = (freqs - lo) / (mid - lo)
    down = (hi - freqs) / (hi - mid)
    return np.maximum(0, np.minimum(up, down))                     # (n_mels, n_fft // 2 + 1)


def log_mel(x):
    p = stft_power(x)                                              # (T, 201)
    mel = p @ mel_filterbank().T                                   # (T, 80)
    return np.log10(np.maximum(mel, 1e-10))


# ---------------------------------------------------------------- 3. checks
def checks(x):
    import torch
    N = len(x)
    p = stft_power(x, center=False)
    assert p.shape == ((N - WIN) // HOP + 1, N_FFT // 2 + 1) == (98, 201)
    assert stft_power(x).shape[0] == 1 + N // HOP == 101           # center=True pads n_fft/2 on both sides
    fb = mel_filterbank()
    assert fb.shape == (80, 201) and (fb.sum(1) > 0).all()         # no empty mel filter
    ref = torch.stft(torch.from_numpy(x.astype(np.float64)), n_fft=N_FFT, hop_length=HOP, win_length=WIN,
                     window=torch.hann_window(WIN, dtype=torch.float64), center=True,
                     pad_mode="reflect", return_complex=True).abs().pow(2).T.numpy()
    err = np.abs(ref - stft_power(x.astype(np.float64))).max() / ref.max()
    assert err < 1e-10, err
    lm = log_mel(x)
    print(f"wave {x.shape}  power {stft_power(x).shape}  log-mel {lm.shape}  "
          f"max rel err vs torch.stft {err:.1e}")
    return lm


# ---------------------------------------------------------------- 4. figure
def plot(x, path=OUT):
    t = np.arange(len(x)) / SR
    p = stft_power(x)
    spec_db = 10 * np.log10(np.maximum(p, 1e-10))
    spec_db = np.maximum(spec_db, spec_db.max() - 80)
    mel_db = 10 * np.log10(np.maximum(p @ mel_filterbank().T, 1e-10))
    mel_db = np.maximum(mel_db, mel_db.max() - 80)
    T = p.shape[0]
    t_end = (T - 1) * HOP / SR

    fig = plt.figure(figsize=(8.4, 8.0))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 0.025], hspace=0.45, wspace=0.03)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    ax2 = fig.add_subplot(gs[2, 0], sharex=ax0)

    ax0.plot(t, x, lw=0.5, color="#2f5d8a")
    ax0.set_ylim(-1.05, 1.25)
    ax0.set_ylabel("amplitude")
    ax0.set_title("(a) Waveform: 16 kHz, mono, normalized to [-1, 1]", fontsize=10.5, loc="left")
    for (a, b), lab in zip([(0.08, 0.30), (0.30, 0.45), (0.45, 0.62), (0.68, 0.81), (0.84, 0.98)],
                           ["/a/", "glide", "/i/", "/s/", "/a/"]):
        ax0.axvspan(a, b, color="#efe8f6" if lab == "/s/" else "#f3f5f7", zorder=0)
        ax0.text((a + b) / 2, 1.08, lab, ha="center", va="center", fontsize=9)

    im1 = ax1.imshow(spec_db.T, origin="lower", aspect="auto", cmap="magma",
                     extent=[0, t_end, 0, SR / 2 / 1000])
    ax1.set_ylabel("frequency (kHz)")
    ax1.set_title("(b) STFT log power: 25 ms Hann window, 10 ms hop, 201 bins", fontsize=10.5, loc="left")
    ax1.annotate("F1", xy=(0.18, 0.72), xytext=(0.12, 4.2), color="white", fontsize=9,
                 arrowprops=dict(arrowstyle="->", color="white", lw=0.8))
    ax1.annotate("F2", xy=(0.53, 2.3), xytext=(0.50, 5.0), color="white", fontsize=9,
                 arrowprops=dict(arrowstyle="->", color="white", lw=0.8))
    ax1.text(0.745, 7.2, "noise", color="white", ha="center", fontsize=9)
    cb1 = fig.colorbar(im1, cax=fig.add_subplot(gs[1, 1]))
    cb1.set_label("dB", fontsize=9)

    im2 = ax2.imshow(mel_db.T, origin="lower", aspect="auto", cmap="magma",
                     extent=[0, t_end, 0, N_MELS])
    ax2.set_ylabel("mel band index")
    ax2.set_xlabel("time (s)")
    ax2.set_title("(c) Log-mel: 80 triangular filters on the mel scale (0-8 kHz)", fontsize=10.5, loc="left")
    cb2 = fig.colorbar(im2, cax=fig.add_subplot(gs[2, 1]))
    cb2.set_label("dB", fontsize=9)
    ax0.set_xlim(0, t_end)
    for ax in (ax0, ax1):
        plt.setp(ax.get_xticklabels(), visible=False)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print("saved", os.path.normpath(path))


if __name__ == "__main__":
    x = synth()
    checks(x)
    plot(x)
