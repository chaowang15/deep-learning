"""Generate quantitative benchmark data (JSON) and 4 publication-quality English
figures (300 dpi PNG) for:
  - efficient-inference/index.md:
      assets/efficient-inference/kv_and_speculative.png
      assets/efficient-inference/flash_and_quant.png
      assets/efficient-inference/bench_results.json
  - large-scale-training/index.md:
      assets/large-scale-training/zero_memory_breakdown.png
      assets/large-scale-training/ring_allreduce_scaling.png
      assets/large-scale-training/bench_results.json

Runs on CPU in a few seconds with numpy, torch, and matplotlib.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import torch

# Repo root is two levels above code/systems/bench_figs.py
ROOT = Path(__file__).resolve().parents[2]
EFF_DIR = ROOT / "assets" / "efficient-inference"
TRN_DIR = ROOT / "assets" / "large-scale-training"
EFF_DIR.mkdir(parents=True, exist_ok=True)
TRN_DIR.mkdir(parents=True, exist_ok=True)

# Clean, consistent publication style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#e2e8f0",
    "legend.framealpha": 0.94,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
})

# Colorblind-friendly palette
C_BLUE = "#2563eb"
C_ORANGE = "#ea580c"
C_GREEN = "#16a34a"
C_PURPLE = "#7c3aed"
C_RED = "#dc2626"
C_GRAY = "#64748b"
C_TEAL = "#0d9488"


# =============================================================================
# 1. Efficient Inference: KV Cache & Speculative Decoding
# =============================================================================

def bench_kv_cache() -> dict:
    """Analytical + PyTorch tensor verification of KV Cache memory (BF16, B=1)."""
    models = {
        "Llama-2 7B (MHA, h_kv=32)": {"L": 32, "h_kv": 32, "d_h": 128},
        "Llama-3 8B (GQA, h_kv=8)": {"L": 32, "h_kv": 8, "d_h": 128},
        "Llama-2 70B (MHA, h_kv=64)": {"L": 80, "h_kv": 64, "d_h": 128},
        "Llama-2 70B (GQA, h_kv=8)": {"L": 80, "h_kv": 8, "d_h": 128},
    }
    ctx_lengths = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
    bytes_per_elem = 2  # bf16

    results = {"context_lengths": ctx_lengths, "models": {}}
    for name, cfg in models.items():
        L, h_kv, d_h = cfg["L"], cfg["h_kv"], cfg["d_h"]
        # Verify single-layer tensor allocation in PyTorch at T=1024
        k_one = torch.empty((1, h_kv, 1024, d_h), dtype=torch.bfloat16)
        v_one = torch.empty((1, h_kv, 1024, d_h), dtype=torch.bfloat16)
        measured_bytes_1k = L * (
            k_one.numel() * k_one.element_size()
            + v_one.numel() * v_one.element_size()
        )
        formula_bytes_1k = 2 * L * h_kv * d_h * 1024 * bytes_per_elem
        assert measured_bytes_1k == formula_bytes_1k, "KV cache formula mismatch!"

        gb_list = [
            round(2 * L * h_kv * d_h * T * bytes_per_elem / 1e9, 4)
            for T in ctx_lengths
        ]
        results["models"][name] = {
            **cfg,
            "bytes_per_token": 2 * L * h_kv * d_h * bytes_per_elem,
            "verified_1k_bytes": measured_bytes_1k,
            "memory_gb": gb_list,
        }
    return results


def bench_speculative() -> dict:
    """Analytical + Monte Carlo simulation of speculative decoding speedup."""
    c_cost = 0.05  # draft forward latency / target forward latency
    k_values = [2, 4, 6, 8]
    alphas_dense = np.linspace(0.1, 0.98, 89)
    alphas_mc = [0.3, 0.5, 0.7, 0.8, 0.9]
    n_trials = 20000
    rng = np.random.default_rng(42)

    def theory_expected_tokens(alpha: float, k: int) -> float:
        if abs(1.0 - alpha) < 1e-9:
            return float(k + 1)
        return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)

    curves = {}
    for k in k_values:
        sp_theory = [
            round(theory_expected_tokens(float(a), k) / (1.0 + c_cost * k), 4)
            for a in alphas_dense
        ]
        # Monte Carlo verification: each draft token accepted independently w.p. alpha
        # On first rejection at position i (0..k-1), emit i+1 tokens (i accepted + 1 resampled);
        # if all k accepted, emit k+1 tokens.
        mc_speedups = []
        mc_tokens = []
        for a in alphas_mc:
            u = rng.random((n_trials, k))
            accepted = u < a
            # Number of consecutive True from index 0
            all_acc = accepted.all(axis=1)
            first_rej = np.argmax(~accepted, axis=1)
            emitted = np.where(all_acc, k + 1, first_rej + 1)
            mean_tok = float(emitted.mean())
            mc_tokens.append(round(mean_tok, 4))
            mc_speedups.append(round(mean_tok / (1.0 + c_cost * k), 4))

        curves[str(k)] = {
            "K": k,
            "speedup_theory": sp_theory,
            "mc_alphas": alphas_mc,
            "mc_mean_tokens": mc_tokens,
            "mc_speedups": mc_speedups,
        }

    # Also verify exact target distribution preservation (matching speculative.py)
    p = np.array([0.40, 0.25, 0.20, 0.10, 0.05])
    q = np.array([0.10, 0.40, 0.20, 0.20, 0.10])
    r = np.maximum(p - q, 0.0)
    r /= r.sum()
    n_mc_dist = 100000
    draft_x = rng.choice(len(p), size=n_mc_dist, p=q)
    accept_prob = np.minimum(1.0, p[draft_x] / q[draft_x])
    acc_mask = rng.random(n_mc_dist) < accept_prob
    resamp = rng.choice(len(p), size=n_mc_dist, p=r)
    final_x = np.where(acc_mask, draft_x, resamp)
    emp_freq = np.bincount(final_x, minlength=len(p)) / n_mc_dist
    tv_dist = float(0.5 * np.abs(emp_freq - p).sum())

    return {
        "draft_cost_ratio_c": c_cost,
        "alphas_dense": [round(float(a), 4) for a in alphas_dense],
        "curves": curves,
        "dist_check": {
            "target_p": p.tolist(),
            "empirical_p": [round(float(x), 4) for x in emp_freq],
            "tv_error": round(tv_dist, 5),
            "empirical_accept_rate": round(float(acc_mask.mean()), 4),
            "theory_accept_rate": round(float(1.0 - 0.5 * np.abs(p - q).sum()), 4),
        },
    }


def plot_kv_and_speculative(kv_data: dict, spec_data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    # --- Left: KV Cache Memory ---
    ctx = np.array(kv_data["context_lengths"])
    styles = [
        ("Llama-2 70B (MHA, h_kv=64)", C_RED, "-", "o"),
        ("Llama-2 7B (MHA, h_kv=32)", C_ORANGE, "-", "s"),
        ("Llama-2 70B (GQA, h_kv=8)", C_BLUE, "-", "^"),
        ("Llama-3 8B (GQA, h_kv=8)", C_GREEN, "-", "D"),
    ]
    for name, color, ls, mk in styles:
        mem = kv_data["models"][name]["memory_gb"]
        ax1.plot(ctx, mem, label=name, color=color, linestyle=ls,
                 marker=mk, markersize=4.5, linewidth=2.0)

    ax1.axhline(80.0, color=C_GRAY, linestyle="--", linewidth=1.2)
    ax1.text(1200, 92.0, "80 GB GPU (A100 / H100)", color=C_GRAY,
             fontsize=8.2, fontweight="bold")

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([1024, 4096, 16384, 65536, 131072])
    ax1.set_xticklabels(["1K", "4K", "16K", "64K", "128K"])
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax1.set_ylim(0.08, 600)
    ax1.set_xlabel("Context Length (Tokens)")
    ax1.set_ylabel("KV Cache Memory (GB, BF16, B=1)")
    ax1.set_title("(a) KV Cache Footprint: MHA vs. GQA")
    ax1.grid(True, which="major", alpha=0.7)
    ax1.legend(loc="lower right", fontsize=7.6)

    # Annotate 8x GQA reduction at 128K for 70B
    ax1.annotate(
        "8x smaller\n(343.6 -> 43.0 GB)",
        xy=(131072, 43.0),
        xytext=(10000, 195.0),
        fontsize=7.8,
        color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
    )

    # --- Right: Speculative Decoding Speedup ---
    alphas = np.array(spec_data["alphas_dense"])
    k_styles = [
        ("2", C_GRAY, "K = 2"),
        ("4", C_BLUE, "K = 4"),
        ("6", C_ORANGE, "K = 6"),
        ("8", C_GREEN, "K = 8"),
    ]
    for k_str, color, lbl in k_styles:
        entry = spec_data["curves"][k_str]
        ax2.plot(alphas, entry["speedup_theory"], color=color, linewidth=2.0, label=lbl)
        ax2.scatter(entry["mc_alphas"], entry["mc_speedups"], color=color,
                    s=28, zorder=5, edgecolors="white", linewidths=0.6)

    # Dummy handle for MC markers in legend
    ax2.scatter([], [], color="#334155", s=26, label="Monte Carlo (20K rounds)")

    ax2.axhline(1.0, color=C_RED, linestyle="--", linewidth=1.1, alpha=0.8)
    ax2.text(0.98, 1.09, "1.0x baseline", ha="right", color=C_RED, fontsize=8.0)

    ax2.set_xlim(0.1, 1.0)
    ax2.set_ylim(0.7, 6.4)
    ax2.set_xlabel(r"Token Acceptance Rate ($\alpha$)")
    ax2.set_ylabel("Effective Speedup (x)")
    ax2.set_title("(b) Speculative Decoding Speedup (draft cost c = 0.05)")
    ax2.grid(True, alpha=0.7)
    ax2.legend(loc="upper left", fontsize=7.8)

    # Highlight sweet spot at alpha=0.8, K=4
    k4_idx = spec_data["curves"]["4"]["mc_alphas"].index(0.8)
    sp_08_k4 = spec_data["curves"]["4"]["mc_speedups"][k4_idx]
    ax2.annotate(
        f"alpha=0.8, K=4:\n{sp_08_k4:.2f}x speedup",
        xy=(0.8, sp_08_k4),
        xytext=(0.45, 3.85),
        fontsize=7.8,
        color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
    )

    fig.tight_layout(w_pad=2.2)
    fig.savefig(EFF_DIR / "kv_and_speculative.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 2. Efficient Inference: FlashAttention Memory & INT8 Quantization Outliers
# =============================================================================

def bench_flash_attention() -> dict:
    """Compare Standard Attention O(N^2) vs FlashAttention O(N) HBM memory,
    and measure numerical error of tiled online softmax vs standard softmax."""
    B, H = 1, 32
    seq_lens = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    # Standard: S and P materialized in HBM as BF16 (2 bytes each -> 4 * B * H * N^2)
    std_mb = [round(4 * B * H * (n ** 2) / 1e6, 4) for n in seq_lens]
    # FlashAttention: stores row-wise m and l in FP32 (2 * 4 * B * H * N)
    flash_mb = [round(8 * B * H * n / 1e6, 4) for n in seq_lens]

    # Empirical online softmax accuracy check (FP32, d=64, Bc=32)
    torch.manual_seed(0)
    d, Bc = 64, 32
    err_checks = {}
    for N in [256, 512, 1024, 2048]:
        q = torch.randn(N, d)
        k = torch.randn(N, d)
        v = torch.randn(N, d)
        ref = torch.softmax(q @ k.T / math.sqrt(d), dim=-1) @ v

        o = torch.zeros(N, d)
        m = torch.full((N, 1), -float("inf"))
        l = torch.zeros(N, 1)
        for j in range(0, N, Bc):
            s = q @ k[j:j + Bc].T / math.sqrt(d)
            m_new = torch.maximum(m, s.max(-1, keepdim=True).values)
            p = torch.exp(s - m_new)
            scale = torch.exp(m - m_new)
            l = l * scale + p.sum(-1, keepdim=True)
            o = o * scale + p @ v[j:j + Bc]
            m = m_new
        out = o / l
        max_err = float((out - ref).abs().max().item())
        err_checks[str(N)] = max_err

    return {
        "B": B,
        "H": H,
        "seq_lengths": seq_lens,
        "standard_hbm_mb": std_mb,
        "flash_hbm_mb": flash_mb,
        "online_softmax_max_abs_err": err_checks,
    }


def bench_quant_outliers() -> dict:
    """Measure INT8 symmetric quantization error (SNR and Max Abs Error) for
    per-tensor vs per-channel scaling under injected weight outliers."""
    torch.manual_seed(0)
    out_dim, in_dim = 1024, 1024
    W_base = torch.randn(out_dim, in_dim) * 0.02
    x = torch.randn(8, in_dim)

    outlier_vals = [0.08, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    pt_snr, pc_snr = [], []
    pt_maxerr, pc_maxerr = [], []
    pt_out_maxerr, pc_out_maxerr = [], []
    pt_out_rel, pc_out_rel = [], []

    for ov in outlier_vals:
        W = W_base.clone()
        # Inject one outlier weight (matching quant_int8.py)
        W[0, 0] = ov
        y_ref = x @ W.T
        sig_power = float((W ** 2).sum().item())

        # Per-tensor symmetric INT8
        s_t = W.abs().max() / 127.0
        W_qt = torch.clamp(torch.round(W / s_t), -127, 127) * s_t
        err_t = W - W_qt
        snr_t = 10.0 * math.log10(sig_power / float((err_t ** 2).sum().item()))
        max_t = float(err_t.abs().max().item())
        y_t = x @ W_qt.T
        out_max_t = float((y_t - y_ref).abs().max().item())
        rel_t = float(((y_t - y_ref).norm() / y_ref.norm()).item())

        # Per-channel (per output row) symmetric INT8
        s_c = W.abs().amax(dim=1, keepdim=True) / 127.0
        W_qc = torch.clamp(torch.round(W / s_c), -127, 127) * s_c
        err_c = W - W_qc
        snr_c = 10.0 * math.log10(sig_power / float((err_c ** 2).sum().item()))
        max_c = float(err_c.abs().max().item())
        y_c = x @ W_qc.T
        out_max_c = float((y_c - y_ref).abs().max().item())
        rel_c = float(((y_c - y_ref).norm() / y_ref.norm()).item())

        pt_snr.append(round(snr_t, 2))
        pc_snr.append(round(snr_c, 2))
        pt_maxerr.append(round(max_t, 5))
        pc_maxerr.append(round(max_c, 5))
        pt_out_maxerr.append(round(out_max_t, 4))
        pc_out_maxerr.append(round(out_max_c, 4))
        pt_out_rel.append(round(rel_t, 4))
        pc_out_rel.append(round(rel_c, 4))

    return {
        "matrix_shape": [out_dim, in_dim],
        "weight_std": 0.02,
        "outlier_magnitudes": outlier_vals,
        "per_tensor_snr_db": pt_snr,
        "per_channel_snr_db": pc_snr,
        "per_tensor_max_abs_err": pt_maxerr,
        "per_channel_max_abs_err": pc_maxerr,
        "per_tensor_output_max_abs_err": pt_out_maxerr,
        "per_channel_output_max_abs_err": pc_out_maxerr,
        "per_tensor_output_rel_err": pt_out_rel,
        "per_channel_output_rel_err": pc_out_rel,
    }


def plot_flash_and_quant(flash_data: dict, quant_data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    # --- Left: Standard vs FlashAttention Memory ---
    seq = np.array(flash_data["seq_lengths"])
    std_mb = np.array(flash_data["standard_hbm_mb"])
    fl_mb = np.array(flash_data["flash_hbm_mb"])

    ax1.plot(seq, std_mb, color=C_RED, marker="o", markersize=4.5, linewidth=2.1,
             label=r"Standard Attention: $O(N^2)$ (S & P in HBM)")
    ax1.plot(seq, fl_mb, color=C_BLUE, marker="s", markersize=4.5, linewidth=2.1,
             label=r"FlashAttention: $O(N)$ (stats $m, l$ in HBM)")
    ax1.fill_between(seq, fl_mb, std_mb, color=C_BLUE, alpha=0.07)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([256, 1024, 4096, 16384, 32768])
    ax1.set_xticklabels(["256", "1K", "4K", "16K", "32K"])
    ax1.set_ylim(0.03, 4e5)
    ax1.set_xlabel("Sequence Length N (Tokens)")
    ax1.set_ylabel("Extra HBM Memory (MB, H=32, B=1)")
    ax1.set_title("(a) Attention HBM Footprint & Numerical Accuracy")
    ax1.grid(True, which="major", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=7.6)

    # Annotate gap at N=16K
    idx_16k = flash_data["seq_lengths"].index(16384)
    ratio_16k = std_mb[idx_16k] / fl_mb[idx_16k]
    ax1.annotate(
        f"N=16K: {std_mb[idx_16k]/1000:.1f} GB vs {fl_mb[idx_16k]:.1f} MB\n({ratio_16k:,.0f}x reduction)",
        xy=(16384, fl_mb[idx_16k]),
        xytext=(1200, 12.0),
        fontsize=7.8,
        color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
    )

    # Empirical online softmax error box
    max_err_all = max(flash_data["online_softmax_max_abs_err"].values())
    ax1.text(
        0.97, 0.06,
        f"Online Softmax (FP32, N=256..2048)\nMax |Flash - Ref| = {max_err_all:.2e}",
        transform=ax1.transAxes,
        ha="right", va="bottom",
        fontsize=7.6,
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd", lw=0.9),
    )

    # --- Right: INT8 Quantization SNR & Max Abs Error ---
    ov = np.array(quant_data["outlier_magnitudes"])
    ax2.plot(ov, quant_data["per_channel_snr_db"], color=C_BLUE, marker="s",
             markersize=4.8, linewidth=2.1, label="Per-Channel SNR (dB)")
    ax2.plot(ov, quant_data["per_tensor_snr_db"], color=C_RED, marker="o",
             markersize=4.8, linewidth=2.1, label="Per-Tensor SNR (dB)")

    ax2.set_xscale("log")
    ax2.set_xticks(ov)
    ax2.set_xticklabels([f"{v:g}" for v in ov])
    ax2.set_ylim(0, 48)
    ax2.set_xlabel("Injected Outlier Magnitude (base std = 0.02)")
    ax2.set_ylabel("Weight Reconstruction SNR (dB)", color="#1e293b")
    ax2.set_title("(b) INT8 Symmetric Quantization Under Outliers")
    ax2.grid(True, alpha=0.7)

    # Twin axis for Output Max Abs Error
    ax2_r = ax2.twinx()
    ax2_r.plot(ov, quant_data["per_channel_output_max_abs_err"], color=C_TEAL,
               linestyle="--", marker="^", markersize=4.5, linewidth=1.7,
               label="Per-Channel Out Max |Err|")
    ax2_r.plot(ov, quant_data["per_tensor_output_max_abs_err"], color=C_ORANGE,
               linestyle="--", marker="v", markersize=4.5, linewidth=1.7,
               label="Per-Tensor Out Max |Err|")
    ax2_r.set_ylabel("Output Max Abs Error |y_q - y|", color=C_ORANGE)
    ax2_r.set_ylim(0, max(quant_data["per_tensor_output_max_abs_err"]) * 1.18)
    ax2_r.tick_params(axis="y", colors=C_ORANGE)

    # Combined legend in clean spot
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center left", fontsize=7.2)

    # Annotate output relative error at outlier=5.0
    idx5 = quant_data["outlier_magnitudes"].index(5.0)
    ax2.annotate(
        f"Outlier = 5.0:\nPer-tensor out err = {quant_data['per_tensor_output_rel_err'][idx5]*100:.1f}%\n"
        f"Per-channel out err = {quant_data['per_channel_output_rel_err'][idx5]*100:.2f}%",
        xy=(5.0, quant_data["per_tensor_snr_db"][idx5]),
        xytext=(0.085, 3.2),
        fontsize=7.4,
        color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff7ed", ec="#fdba74", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
    )

    fig.tight_layout(w_pad=2.2)
    fig.savefig(EFF_DIR / "flash_and_quant.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 3. Large-Scale Training: ZeRO Memory Breakdown
# =============================================================================

def bench_zero_memory() -> dict:
    """Exact per-GPU memory breakdown (Params, Grads, Optimizer, Activations)
    for a 7B Transformer across DDP, ZeRO-1, ZeRO-2, ZeRO-3, ZeRO-3+CKPT
    at N = 1, 4, 8, 16, 64 GPUs."""
    params = 7e9
    L, s, b, h = 32, 4096, 1, 4096
    gpu_counts = [1, 4, 8, 16, 64]

    # Activations (FlashAttention enabled, BF16):
    # Standard: L * 34 * s * b * h bytes; With activation checkpointing: L * 2 * s * b * h bytes
    act_flash_gb = L * 34 * s * b * h / 1e9
    act_ckpt_gb = L * 2 * s * b * h / 1e9

    configs = [
        ("DDP", 0, False),
        ("ZeRO-1", 1, False),
        ("ZeRO-2", 2, False),
        ("ZeRO-3", 3, False),
        ("ZeRO-3 + CKPT", 3, True),
    ]

    breakdown = {}
    for name, stage, ckpt in configs:
        per_n = {}
        for N in gpu_counts:
            p = 2.0 * params / 1e9
            g = 2.0 * params / 1e9
            o = 12.0 * params / 1e9
            if stage >= 1:
                o /= N
            if stage >= 2:
                g /= N
            if stage >= 3:
                p /= N
            act = act_ckpt_gb if ckpt else act_flash_gb
            total = p + g + o + act
            per_n[str(N)] = {
                "params_gb": round(p, 3),
                "grads_gb": round(g, 3),
                "optimizer_gb": round(o, 3),
                "activations_gb": round(act, 3),
                "total_gb": round(total, 3),
            }
        breakdown[name] = per_n

    return {
        "model": {"name": "7B Transformer (BF16 + Adam, FlashAttn)",
                  "params": params, "L": L, "s": s, "b": b, "h": h},
        "gpu_counts": gpu_counts,
        "strategies": breakdown,
    }


def plot_zero_memory(zero_data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    strategies = ["DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3", "ZeRO-3 + CKPT"]
    short_labels = ["DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3", "ZeRO-3\n+ CKPT"]

    # --- Left: Stacked Breakdown at N = 8 GPUs ---
    x = np.arange(len(strategies))
    p_vals = np.array([zero_data["strategies"][s]["8"]["params_gb"] for s in strategies])
    g_vals = np.array([zero_data["strategies"][s]["8"]["grads_gb"] for s in strategies])
    o_vals = np.array([zero_data["strategies"][s]["8"]["optimizer_gb"] for s in strategies])
    a_vals = np.array([zero_data["strategies"][s]["8"]["activations_gb"] for s in strategies])
    totals = p_vals + g_vals + o_vals + a_vals

    w = 0.56
    ax1.bar(x, p_vals, width=w, color=C_BLUE, label="Parameters (BF16)")
    ax1.bar(x, g_vals, width=w, bottom=p_vals, color=C_ORANGE, label="Gradients (BF16)")
    ax1.bar(x, o_vals, width=w, bottom=p_vals + g_vals, color=C_GREEN, label="Optimizer (FP32)")
    ax1.bar(x, a_vals, width=w, bottom=p_vals + g_vals + o_vals, color=C_PURPLE, label="Activations (FlashAttn)")

    for i, tot in enumerate(totals):
        ax1.text(i, tot + 2.5, f"{tot:.1f} GB", ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color="#1e293b")

    ax1.axhline(80.0, color=C_RED, linestyle="--", linewidth=1.2)
    ax1.text(4.35, 82.5, "80 GB GPU", ha="right", color=C_RED,
             fontsize=8.0, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels)
    ax1.set_ylim(0, 148)
    ax1.set_ylabel("Per-GPU Memory (GB)")
    ax1.set_title("(a) 7B Per-GPU Memory Breakdown (N = 8 GPUs)")
    ax1.grid(True, axis="y", alpha=0.7)
    ax1.legend(loc="upper right", fontsize=7.6)

    # --- Right: Total Per-GPU Memory vs GPU Count ---
    ns = zero_data["gpu_counts"]
    x_pos = np.arange(len(ns))
    curve_styles = [
        ("DDP", C_RED, "-", "o"),
        ("ZeRO-1", C_ORANGE, "-", "s"),
        ("ZeRO-2", C_GREEN, "-", "^"),
        ("ZeRO-3", C_BLUE, "-", "D"),
        ("ZeRO-3 + CKPT", C_PURPLE, "-", "v"),
    ]
    for s_name, color, ls, mk in curve_styles:
        y = [zero_data["strategies"][s_name][str(n)]["total_gb"] for n in ns]
        ax2.plot(x_pos, y, label=s_name, color=color, linestyle=ls,
                 marker=mk, markersize=5.0, linewidth=2.0)

    ax2.axhline(80.0, color=C_GRAY, linestyle="--", linewidth=1.1)
    ax2.text(3.98, 82.8, "80 GB (A100/H100)", ha="right", color=C_GRAY, fontsize=7.8, fontweight="bold")
    ax2.axhline(24.0, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax2.text(0.05, 26.5, "24 GB (RTX 4090)", color="#64748b", fontsize=7.6)

    # Annotate 64-GPU endpoints for ZeRO-3 vs ZeRO-3+CKPT
    z3_64 = zero_data["strategies"]["ZeRO-3"]["64"]["total_gb"]
    z3c_64 = zero_data["strategies"]["ZeRO-3 + CKPT"]["64"]["total_gb"]
    ax2.annotate(
        f"ZeRO-3 @64: {z3_64:.1f} GB\n(act floor 18.3 GB)",
        xy=(4, z3_64),
        xytext=(2.15, 63.0),
        fontsize=7.5,
        color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
    )
    ax2.annotate(
        f"ZeRO-3+CKPT @64: {z3c_64:.1f} GB",
        xy=(4, z3c_64),
        xytext=(0.15, 5.0),
        fontsize=7.5,
        color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.22", fc="#faf5ff", ec="#d8b4fe", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.9),
    )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([str(n) for n in ns])
    ax2.set_ylim(0, 148)
    ax2.set_xlabel("Number of GPUs (N)")
    ax2.set_ylabel("Total Per-GPU Memory (GB)")
    ax2.set_title("(b) Per-GPU Memory Scaling Across GPU Counts")
    ax2.grid(True, alpha=0.7)
    ax2.legend(loc="upper right", fontsize=7.6, ncol=2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(TRN_DIR / "zero_memory_breakdown.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 4. Large-Scale Training: Ring AllReduce & DP Scaling Efficiency
# =============================================================================

def simulate_ring_allreduce(xs: list[np.ndarray]) -> tuple[list[np.ndarray], float]:
    """Exact ring all-reduce simulation (matching ring_allreduce.py)."""
    P = len(xs)
    chunks = [np.array_split(x.copy(), P) for x in xs]
    sent = 0
    for k in range(P - 1):
        msgs = [(i, (i - k) % P, chunks[i][(i - k) % P].copy()) for i in range(P)]
        for i, c, data in msgs:
            chunks[(i + 1) % P][c] += data
            sent += data.size
    for k in range(P - 1):
        msgs = [(i, (i + 1 - k) % P, chunks[i][(i + 1 - k) % P].copy()) for i in range(P)]
        for i, c, data in msgs:
            chunks[(i + 1) % P][c] = data
            sent += data.size
    return [np.concatenate(c) for c in chunks], sent / P


def bench_ring_allreduce() -> dict:
    """Verify Ring AllReduce volume 2(P-1)/P * M vs Parameter Server 2(P-1)M,
    and compute DP scaling efficiency under different comm/compute ratios."""
    p_vol = [2, 4, 8, 16, 32, 64, 128]
    ring_theory = [round(2.0 * (p - 1) / p, 5) for p in p_vol]
    ps_theory = [float(2 * (p - 1)) for p in p_vol]

    # Empirical simulation verification for P in {2, 4, 8, 16, 32}
    rng = np.random.default_rng(0)
    M_sim = 1024
    sim_checks = {}
    for p in [2, 4, 8, 16, 32]:
        xs = [rng.normal(size=M_sim) for _ in range(p)]
        out, per_gpu_elems = simulate_ring_allreduce(xs)
        ref = sum(xs)
        ok = all(np.allclose(o, ref) for o in out)
        assert ok, f"Ring AllReduce failed for P={p}"
        sim_checks[str(p)] = {
            "correct": ok,
            "measured_ratio_M": round(per_gpu_elems / M_sim, 5),
            "theory_ratio_M": round(2.0 * (p - 1) / p, 5),
        }

    # DP Scaling Efficiency model for 7B model (M = 14 GB gradients, T_comp = 0.30 s)
    # T_comm(P) = (2*(P-1)/P) * (M / BW) + 2*(P-1) * t_lat
    # With DDP bucketing overlap: ~90% of comm can overlap with backward pass (T_bwd = 2/3 T_comp),
    # leaving exposed comm = 0.10 * T_comm + max(0, 0.90 * T_comm - T_bwd).
    p_scale = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    M_gb = 14.0
    T_comp = 0.30  # seconds per step per GPU
    T_bwd = (2.0 / 3.0) * T_comp
    t_lat = 40e-6  # 40 us per ring hop

    regimes = [
        ("NVLink (300 GB/s, overlap)", 300.0, True),
        ("InfiniBand (100 GB/s, overlap)", 100.0, True),
        ("InfiniBand (100 GB/s, no overlap)", 100.0, False),
        ("PCIe / 200GbE (25 GB/s, overlap)", 25.0, True),
    ]
    scaling = {}
    for label, bw_gbs, overlap in regimes:
        effs = []
        for p in p_scale:
            if p == 1:
                effs.append(100.0)
                continue
            t_comm = (2.0 * (p - 1) / p) * (M_gb / bw_gbs) + 2.0 * (p - 1) * t_lat
            if overlap:
                t_exposed = 0.10 * t_comm + max(0.0, 0.90 * t_comm - T_bwd)
            else:
                t_exposed = t_comm
            eff = 100.0 * T_comp / (T_comp + t_exposed)
            effs.append(round(eff, 2))
        scaling[label] = {
            "bw_gbs": bw_gbs,
            "overlap": overlap,
            "comm_to_comp_gamma": round((M_gb / bw_gbs) / T_comp, 3),
            "efficiency_pct": effs,
        }

    return {
        "p_vol": p_vol,
        "ring_theory_M": ring_theory,
        "ps_theory_M": ps_theory,
        "ring_sim_checks": sim_checks,
        "p_scale": p_scale,
        "model_grad_gb": M_gb,
        "step_compute_s": T_comp,
        "hop_latency_us": t_lat * 1e6,
        "scaling_regimes": scaling,
    }


def plot_ring_allreduce(ring_data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    # --- Left: Communication Volume ---
    p_vol = np.array(ring_data["p_vol"])
    ax1.plot(p_vol, ring_data["ps_theory_M"], color=C_RED, marker="s",
             markersize=4.5, linewidth=2.0, label=r"Parameter Server (server): $2(P-1)M$")
    ax1.plot(p_vol, ring_data["ring_theory_M"], color=C_BLUE, linewidth=2.2,
             label=r"Ring AllReduce (per GPU): $\frac{2(P-1)}{P}M$")

    # Overlay simulation verification points
    sim_ps = [int(k) for k in ring_data["ring_sim_checks"].keys()]
    sim_vals = [ring_data["ring_sim_checks"][str(p)]["measured_ratio_M"] for p in sim_ps]
    ax1.scatter(sim_ps, sim_vals, color=C_ORANGE, s=36, zorder=6,
                edgecolors="white", linewidths=0.7, label="NumPy simulation (exact match)")

    ax1.axhline(2.0, color=C_BLUE, linestyle="--", linewidth=1.1, alpha=0.75)
    ax1.text(2.1, 2.35, "Asymptote = 2M", color=C_BLUE, fontsize=8.0, fontweight="bold")

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(p_vol)
    ax1.set_xticklabels([str(p) for p in p_vol])
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}M"))
    ax1.set_ylim(0.7, 450)
    ax1.set_xlabel("Number of GPUs (P)")
    ax1.set_ylabel("Bottleneck Comm. Volume (multiples of M)")
    ax1.set_title("(a) Communication Volume: Ring AllReduce vs. PS")
    ax1.grid(True, which="major", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=7.6)

    ax1.annotate(
        "At P = 128:\nPS = 254M vs Ring = 1.98M\n(128x lower bottleneck)",
        xy=(128, 1.98),
        xytext=(12, 8.0),
        fontsize=7.6,
        color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
    )

    # --- Right: DP Scaling Efficiency ---
    p_scale = np.array(ring_data["p_scale"])
    regime_styles = [
        ("NVLink (300 GB/s, overlap)", C_GREEN, "-", "o"),
        ("InfiniBand (100 GB/s, overlap)", C_BLUE, "-", "s"),
        ("InfiniBand (100 GB/s, no overlap)", C_ORANGE, "--", "^"),
        ("PCIe / 200GbE (25 GB/s, overlap)", C_RED, "-", "v"),
    ]
    for label, color, ls, mk in regime_styles:
        entry = ring_data["scaling_regimes"][label]
        gamma = entry["comm_to_comp_gamma"]
        ax2.plot(p_scale, entry["efficiency_pct"], color=color, linestyle=ls,
                 marker=mk, markersize=4.5, linewidth=2.0,
                 label=f"{label} (gamma={gamma:.2f})")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256])
    ax2.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256"])
    ax2.set_ylim(0, 108)
    ax2.set_xlabel("Number of GPUs (P)")
    ax2.set_ylabel("DP Scaling Efficiency (%)")
    ax2.set_title("(b) DP Scaling Efficiency (7B, M=14 GB, T_comp=0.30 s)")
    ax2.grid(True, alpha=0.7)
    ax2.legend(loc="lower left", fontsize=7.0)

    # Annotate overlap benefit at P=64 on IB
    idx64 = ring_data["p_scale"].index(64)
    ib_ov = ring_data["scaling_regimes"]["InfiniBand (100 GB/s, overlap)"]["efficiency_pct"][idx64]
    ib_no = ring_data["scaling_regimes"]["InfiniBand (100 GB/s, no overlap)"]["efficiency_pct"][idx64]
    ax2.annotate(
        f"Overlap gain @64 GPUs:\n{ib_no:.1f}% -> {ib_ov:.1f}%",
        xy=(64, ib_ov),
        xytext=(6, 62),
        fontsize=7.6,
        color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#93c5fd", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
    )

    fig.tight_layout(w_pad=2.2)
    fig.savefig(TRN_DIR / "ring_allreduce_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()

    kv_data = bench_kv_cache()
    spec_data = bench_speculative()
    plot_kv_and_speculative(kv_data, spec_data)

    flash_data = bench_flash_attention()
    quant_data = bench_quant_outliers()
    plot_flash_and_quant(flash_data, quant_data)

    eff_json = {
        "kv_cache": kv_data,
        "speculative_decoding": spec_data,
        "flash_attention": flash_data,
        "int8_quantization": quant_data,
    }
    (EFF_DIR / "bench_results.json").write_text(
        json.dumps(eff_json, indent=2), encoding="utf-8"
    )

    zero_data = bench_zero_memory()
    plot_zero_memory(zero_data)

    ring_data = bench_ring_allreduce()
    plot_ring_allreduce(ring_data)

    trn_json = {
        "zero_memory": zero_data,
        "ring_allreduce": ring_data,
    }
    (TRN_DIR / "bench_results.json").write_text(
        json.dumps(trn_json, indent=2), encoding="utf-8"
    )

    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.2f}s")
    print(f"  -> {EFF_DIR / 'kv_and_speculative.png'}")
    print(f"  -> {EFF_DIR / 'flash_and_quant.png'}")
    print(f"  -> {EFF_DIR / 'bench_results.json'}")
    print(f"  -> {TRN_DIR / 'zero_memory_breakdown.png'}")
    print(f"  -> {TRN_DIR / 'ring_allreduce_scaling.png'}")
    print(f"  -> {TRN_DIR / 'bench_results.json'}")


if __name__ == "__main__":
    main()
