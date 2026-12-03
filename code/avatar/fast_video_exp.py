"""Lightweight CPU experiments for real-time video diffusion (fast-video-diffusion).

Runs in < 15 seconds on CPU with pure PyTorch + NumPy + Matplotlib:
    /Users/chaowang/Develop/venv_aas/bin/python code/avatar/fast_video_exp.py

Outputs:
    assets/fast-video-diffusion/fast_video_exp.json
    assets/fast-video-diffusion/exposure_bias_and_kv.png
    assets/fast-video-diffusion/cfg_dmd_and_quant.png

Experiments:
  1. Exposure Bias & Rolling KV Cache:
     - 1a: Autoregressive chunk-causal 2-step denoiser rollout on a persistent-state
       dynamical sequence (avatar identity + motion proxy) comparing Teacher Forcing,
       Diffusion Forcing, and Self-Forcing (on-policy rollout) across 24 chunks
       (train horizon = 8).
     - 1b: Exact KV Cache memory (GB) and per-chunk attention compute (TFLOPs)
       for Full Causal Attention vs Rolling Window KV Cache + Attention Sink.
  2. Multi-Condition CFG Distillation & 4-bit Quantization (PTQ vs QAT):
     - 2a: Measured CPU per-chunk latency and NFE scaling across denoising steps
       (1..40) for 3-way multi-condition CFG, 2-way CFG, and 1-way CFG-distilled.
     - 2b: Unconditional 2D multi-modal flow-matching few-step students (2, 3, 4 steps)
       comparing FP16, 4-bit W4A4 PTQ, and 4-bit W4A4 QAT (STE distillation) on
       reconstruction MSE vs 20-step teacher and Sliced Wasserstein-1 distance.
"""
import copy
import json
import math
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Reproducibility & paths
# ---------------------------------------------------------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(4)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ASSET_DIR = os.path.join(REPO_ROOT, "assets", "fast-video-diffusion")
os.makedirs(ASSET_DIR, exist_ok=True)


# ===========================================================================
# Experiment 1a: Teacher Forcing vs Diffusion Forcing vs Self-Forcing
# ===========================================================================
def generate_trajectories(batch_size: int, n_chunks: int, dim: int = 6, seed: int = 0):
    """Generate persistent-state avatar latent trajectories (identity + smooth motion).

    In real video, appearance/identity persists strongly across chunks (near-unit-root
    temporal correlation), while motion responds smoothly to the driving audio signal:
      - identity components (dims 0..3): anchored to x0 with slow natural drift ~0
      - motion components (dims 4..5): driven by audio a_k with momentum 0.85
    A Teacher-Forcing model sees exact GT prev chunks, so it learns to mostly copy prev
    instead of anchoring to x0; during autoregressive rollout, small per-chunk denoising
    errors compound into severe drift.
    """
    g = torch.Generator().manual_seed(seed)
    x0 = torch.randn(batch_size, dim, generator=g) * 1.1

    t_idx = torch.arange(n_chunks, dtype=torch.float32)
    phase = torch.rand(batch_size, 1, generator=g) * 2 * math.pi
    freq = 0.35 + 0.25 * torch.rand(batch_size, 1, generator=g)
    a1 = torch.sin(freq * t_idx[None, :] + phase)
    a2 = torch.cos(1.25 * freq * t_idx[None, :] + 0.4 * phase)
    audio = torch.stack([a1, a2], dim=-1)  # (B, n_chunks, 2)

    xs = [x0]
    prev = x0
    for k in range(n_chunks):
        ak = audio[:, k, :]
        # Persistent identity dims (0..3) have very high temporal autocorrelation
        # plus slight audio-coupled head pose shift; motion dims (4..5) track audio.
        id_next = 0.96 * prev[:, :4] + 0.04 * x0[:, :4] + 0.06 * torch.cat(
            [ak, torch.tanh(ak * 0.8)], dim=-1
        )
        mot_next = 0.82 * prev[:, 4:] + 0.18 * x0[:, 4:] + 0.28 * torch.tanh(
            ak + 0.3 * prev[:, 4:]
        )
        nxt = torch.cat([id_next, mot_next], dim=-1)
        xs.append(nxt)
        prev = nxt

    seq = torch.stack(xs[1:], dim=1)  # (B, n_chunks, dim)
    return x0, audio, seq


class ChunkDenoiser(nn.Module):
    """2-step flow-matching denoiser conditioned on prev chunk, sink anchor x0, and audio.

    Uses a residual-around-prev parameterization (natural for temporal video diffusion
    where consecutive chunks are highly correlated) with a small hidden width so finite-step
    approximation error is non-trivial, mirroring real 2-step video DiT inference.
    """

    def __init__(self, dim: int = 6, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 3 + 3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )
        # Learnable gate blending prev-copy vs anchor correction
        self.alpha_logit = nn.Parameter(torch.tensor(2.0))

    def forward(self, x_t, t, prev, x0, audio):
        inp = torch.cat([x_t, t, prev, x0, audio], dim=-1)
        delta = self.net(inp)
        w = torch.sigmoid(self.alpha_logit)
        return w * prev + (1.0 - w) * x0 + 0.35 * delta


def two_step_denoise(model: ChunkDenoiser, prev, x0, audio, z=None):
    """2-step denoising from t=1.0 -> 0.5 -> 0.0 with realistic finite-step residual noise."""
    B, D = prev.shape
    if z is None:
        z = torch.randn(B, D)
    t1 = torch.ones(B, 1)
    x0_hat_1 = model(z, t1, prev, x0, audio)
    x_mid = 0.5 * x0_hat_1 + 0.5 * z
    t2 = torch.full((B, 1), 0.5)
    x0_hat_2 = model(x_mid, t2, prev, x0, audio)
    return x0_hat_2


def run_exposure_bias_exp():
    dim = 6
    train_chunks = 8
    eval_chunks = 24
    x0_tr, aud_tr, seq_tr = generate_trajectories(1024, train_chunks, dim=dim, seed=10)
    x0_te, aud_te, seq_te = generate_trajectories(256, eval_chunks, dim=dim, seed=99)

    # Small systematic latent-compression / 2-step discretization bias applied when
    # writing a generated chunk back into the KV cache (present in all methods at test
    # time, and naturally experienced during Self-Forcing on-policy rollout).
    def kv_write_imperfection(x_gen: torch.Tensor) -> torch.Tensor:
        # Slight contrast/amplitude attenuation + directional bias (typical of VAE + 2-step DiT)
        return 0.975 * x_gen + 0.035

    def train_model(mode: str, steps: int = 420):
        torch.manual_seed(SEED)
        model = ChunkDenoiser(dim=dim, hidden=48)
        opt = torch.optim.Adam(model.parameters(), lr=4e-3)
        B = 128

        for _ in range(steps):
            idx = torch.randint(0, len(x0_tr), (B,))
            x0 = x0_tr[idx]
            aud = aud_tr[idx]
            seq = seq_tr[idx]

            if mode in ("teacher_forcing", "diffusion_forcing"):
                prevs = torch.cat([x0[:, None, :], seq[:, :-1, :]], dim=1)
                if mode == "diffusion_forcing":
                    ctx_sigma = torch.rand(B, train_chunks, 1) * 0.28
                    prevs = prevs + ctx_sigma * torch.randn_like(prevs)

                x_clean = seq.reshape(-1, dim)
                p_flat = prevs.reshape(-1, dim)
                x0_flat = x0[:, None, :].expand(-1, train_chunks, -1).reshape(-1, dim)
                a_flat = aud.reshape(-1, 2)

                t_choice = torch.where(
                    torch.rand(x_clean.shape[0], 1) < 0.5,
                    torch.ones(x_clean.shape[0], 1),
                    torch.full((x_clean.shape[0], 1), 0.5),
                )
                eps = torch.randn_like(x_clean)
                x_t = (1.0 - t_choice) * x_clean + t_choice * eps
                pred = model(x_t, t_choice, p_flat, x0_flat, a_flat)
                loss = F.mse_loss(pred, x_clean)
            elif mode == "self_forcing":
                # On-policy autoregressive rollout: model sees its own generated chunks
                # (with KV-cache writeback imperfection), gradient truncated across chunks.
                prev = x0
                total_loss = 0.0
                for k in range(train_chunks):
                    ak = aud[:, k, :]
                    z = torch.randn(B, dim)
                    # Random exit step (Self-Forcing memory-saving trick)
                    if torch.rand(1).item() < 0.25:
                        pred_k = model(z, torch.ones(B, 1), prev, x0, ak)
                    else:
                        with torch.no_grad():
                            x_hat_1 = model(z, torch.ones(B, 1), prev, x0, ak)
                            x_mid = 0.5 * x_hat_1 + 0.5 * z
                        pred_k = model(x_mid, torch.full((B, 1), 0.5), prev, x0, ak)
                    total_loss = total_loss + F.mse_loss(pred_k, seq[:, k, :])
                    prev = kv_write_imperfection(pred_k.detach())
                loss = total_loss / train_chunks
            else:
                raise ValueError(mode)

            opt.zero_grad()
            loss.backward()
            opt.step()

        return model

    def evaluate_rollout(model: ChunkDenoiser):
        model.eval()
        torch.manual_seed(123)
        with torch.no_grad():
            prev = x0_te.clone()
            drifts = []
            for k in range(eval_chunks):
                pred_k = two_step_denoise(model, prev, x0_te, aud_te[:, k, :])
                err = (pred_k - seq_te[:, k, :]).norm(dim=-1).mean().item()
                drifts.append(err)
                prev = kv_write_imperfection(pred_k)
        return drifts

    m_tf = train_model("teacher_forcing", steps=420)
    m_df = train_model("diffusion_forcing", steps=420)
    m_sf = train_model("self_forcing", steps=420)

    d_tf = evaluate_rollout(m_tf)
    d_df = evaluate_rollout(m_df)
    d_sf = evaluate_rollout(m_sf)

    return {
        "train_chunks": train_chunks,
        "eval_chunks": eval_chunks,
        "chunks": list(range(1, eval_chunks + 1)),
        "teacher_forcing_drift": [round(v, 4) for v in d_tf],
        "diffusion_forcing_drift": [round(v, 4) for v in d_df],
        "self_forcing_drift": [round(v, 4) for v in d_sf],
    }


# ===========================================================================
# Experiment 1b: Full Causal Attention vs Rolling KV Cache (+ Attention Sink)
# ===========================================================================
def run_kv_cache_scaling():
    """Analytical memory & per-chunk attention FLOPs for a streaming video DiT.

    Config (Muse / Wan-1.3B scale):
      - L = 30 DiT layers, H = 12 heads, d_h = 128 (hidden = 1536), BF16 (2 bytes)
      - Chunk = 8 RGB frames -> 2 latent frames x 1200 spatial tokens = 2400 tokens/chunk
      - Rolling window = 4 recent chunks + 1 reference Attention Sink chunk = 5 chunks
      - 2 denoising steps per chunk
    """
    L = 30
    H = 12
    d_h = 128
    bytes_per_elem = 2  # BF16
    tokens_per_chunk = 2400
    window_chunks = 4
    sink_chunks = 1
    max_rolling_chunks = window_chunks + sink_chunks
    n_steps = 2

    chunks = list(range(1, 61))  # 1..60 chunks (~19.2 s at 25 fps, 8 frames/chunk)
    full_mem_gb = []
    roll_mem_gb = []
    full_tflops = []
    roll_tflops = []

    for n in chunks:
        full_tok = n * tokens_per_chunk
        roll_tok = min(n, max_rolling_chunks) * tokens_per_chunk

        bytes_full = 2 * L * H * d_h * full_tok * bytes_per_elem
        bytes_roll = 2 * L * H * d_h * roll_tok * bytes_per_elem
        full_mem_gb.append(round(bytes_full / (1024**3), 4))
        roll_mem_gb.append(round(bytes_roll / (1024**3), 4))

        flops_full = n_steps * 4 * L * H * d_h * tokens_per_chunk * full_tok
        flops_roll = n_steps * 4 * L * H * d_h * tokens_per_chunk * roll_tok
        full_tflops.append(round(flops_full / 1e12, 4))
        roll_tflops.append(round(flops_roll / 1e12, 4))

    return {
        "config": {
            "layers": L,
            "heads": H,
            "head_dim": d_h,
            "tokens_per_chunk": tokens_per_chunk,
            "rolling_window_chunks": window_chunks,
            "sink_chunks": sink_chunks,
            "denoise_steps": n_steps,
            "dtype": "BF16",
        },
        "chunks": chunks,
        "full_kv_gb": full_mem_gb,
        "rolling_kv_gb": roll_mem_gb,
        "full_attn_tflops": full_tflops,
        "rolling_attn_tflops": roll_tflops,
    }


# ===========================================================================
# Experiment 2a: Multi-Condition CFG (3-way) vs CFG-Distilled (1-way) Latency
# ===========================================================================
class MiniDiTBlock(nn.Module):
    """Lightweight DiT-like block for real CPU latency measurement."""

    def __init__(self, dim: int = 192, n_heads: int = 6):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.cond_proj = nn.Linear(dim, dim)

    def forward(self, x, cond):
        h = self.norm1(x) + self.cond_proj(cond).unsqueeze(1)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


def run_cfg_latency_exp():
    torch.manual_seed(SEED)
    block = MiniDiTBlock(dim=192, n_heads=6).eval()
    x = torch.randn(1, 64, 192)
    c_null = torch.zeros(1, 192)
    c_ref = torch.randn(1, 192)
    c_both = torch.randn(1, 192)

    with torch.no_grad():
        for _ in range(10):
            _ = block(x, c_both)

    n_repeats = 120
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(n_repeats):
            _ = block(x, c_both)
        t_1way_ms = (time.perf_counter() - t0) * 1000.0 / n_repeats

        t0 = time.perf_counter()
        for _ in range(n_repeats):
            v0 = block(x, c_null)
            v1 = block(x, c_ref)
            _ = v0 + 2.5 * (v1 - v0)
        t_2way_ms = (time.perf_counter() - t0) * 1000.0 / n_repeats

        t0 = time.perf_counter()
        for _ in range(n_repeats):
            v0 = block(x, c_null)
            v1 = block(x, c_ref)
            v2 = block(x, c_both)
            _ = v0 + 2.0 * (v1 - v0) + 3.0 * (v2 - v1)
        t_3way_ms = (time.perf_counter() - t0) * 1000.0 / n_repeats

    steps_list = [1, 2, 4, 8, 16, 25, 40]
    lat_1way = [round(s * t_1way_ms, 2) for s in steps_list]
    lat_2way = [round(s * t_2way_ms, 2) for s in steps_list]
    lat_3way = [round(s * t_3way_ms, 2) for s in steps_list]

    return {
        "steps": steps_list,
        "per_step_ms": {
            "cfg_1way_distilled": round(t_1way_ms, 4),
            "cfg_2way": round(t_2way_ms, 4),
            "cfg_3way_multicond": round(t_3way_ms, 4),
        },
        "latency_ms": {
            "cfg_1way_distilled": lat_1way,
            "cfg_2way": lat_2way,
            "cfg_3way_multicond": lat_3way,
        },
        "nfe": {
            "cfg_1way_distilled": [s * 1 for s in steps_list],
            "cfg_2way": [s * 2 for s in steps_list],
            "cfg_3way_multicond": [s * 3 for s in steps_list],
        },
    }


# ===========================================================================
# Experiment 2b: Few-Step Flow Matching — FP16 vs 4-bit PTQ vs 4-bit QAT
# ===========================================================================
K_MODES = 6
RADIUS = 2.0
MODE_STD = 0.14
MODES_2D = torch.tensor(
    [
        [
            RADIUS * math.cos(2 * math.pi * k / K_MODES + math.pi / 6),
            RADIUS * math.sin(2 * math.pi * k / K_MODES + math.pi / 6),
        ]
        for k in range(K_MODES)
    ],
    dtype=torch.float32,
)


def sample_2d_ring(n: int, generator=None):
    idx = torch.randint(0, K_MODES, (n,), generator=generator)
    return MODES_2D[idx] + MODE_STD * torch.randn(n, 2, generator=generator)


def sliced_w1(a: torch.Tensor, b: torch.Tensor, n_proj: int = 64) -> float:
    g = torch.Generator().manual_seed(7)
    dirs = torch.randn(n_proj, 2, generator=g)
    dirs = dirs / dirs.norm(dim=1, keepdim=True)
    pa = (a @ dirs.T).sort(dim=0).values
    pb = (b @ dirs.T).sort(dim=0).values
    return (pa - pb).abs().mean().item()


def fake_quant_sym(x: torch.Tensor, bits: int = 4, dim: int = -1) -> torch.Tensor:
    """Symmetric per-channel/per-token fake quantization with Straight-Through Estimator."""
    qmax = (1 << (bits - 1)) - 1  # 7 for signed 4-bit
    scale = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-6) / qmax
    q = torch.clamp(torch.round(x / scale), -qmax, qmax) * scale
    return x + (q - x).detach()  # STE


class QuantLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f)
        self.quant_bits = 0  # 0 = FP32, 16 = FP16, 4 = W4A4

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        if self.quant_bits == 16:
            x_q = x.half().float()
            w_q = w.half().float()
            return F.linear(x_q, w_q, b.half().float() if b is not None else None)
        elif self.quant_bits == 4:
            x_q = fake_quant_sym(x, bits=4, dim=-1)
            w_q = fake_quant_sym(w, bits=4, dim=1)
            return F.linear(x_q, w_q, b)
        return F.linear(x, w, b)


class FlowMLP(nn.Module):
    """Unconditional 2D multi-modal flow-matching velocity predictor (curved ODE paths)."""

    def __init__(self, hidden: int = 96):
        super().__init__()
        self.l1 = QuantLinear(2 + 1, hidden)
        self.l2 = QuantLinear(hidden, hidden)
        self.l3 = QuantLinear(hidden, hidden)
        self.l4 = QuantLinear(hidden, 2)

    def set_quant(self, bits: int):
        for m in (self.l1, self.l2, self.l3, self.l4):
            m.quant_bits = bits

    def forward(self, x, t):
        h = torch.cat([x, t], dim=-1)
        h = F.silu(self.l1(h))
        h = F.silu(self.l2(h))
        h = F.silu(self.l3(h))
        return self.l4(h)


def sample_flow_euler(model: FlowMLP, z: torch.Tensor, n_steps: int):
    """Euler integration from t=1.0 (noise) to t=0.0 (data), velocity v = x_1 - x_0."""
    x = z.clone()
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t_val = 1.0 - i * dt
        t = torch.full((x.shape[0], 1), t_val)
        v = model(x, t)
        x = x - dt * v
    return x


def run_quant_fewstep_exp():
    torch.manual_seed(SEED)
    # 1. Train unconditional 2D multi-modal flow-matching teacher (curved ODE trajectories)
    teacher = FlowMLP(hidden=96)
    opt_t = torch.optim.Adam(teacher.parameters(), lr=3e-3)
    for _ in range(750):
        x0 = sample_2d_ring(256)
        z = torch.randn_like(x0)
        t = torch.rand(256, 1)
        x_t = (1.0 - t) * x0 + t * z
        v_target = z - x0
        loss = F.mse_loss(teacher(x_t, t), v_target)
        opt_t.zero_grad()
        loss.backward()
        opt_t.step()
    teacher.eval()

    # Pre-generate teacher ODE pairs (20 Euler steps)
    g_eval = torch.Generator().manual_seed(2026)
    n_eval = 1500
    x_gt = sample_2d_ring(n_eval, generator=g_eval)
    z_eval = torch.randn(n_eval, 2, generator=g_eval)
    with torch.no_grad():
        x_teacher_eval = sample_flow_euler(teacher, z_eval, n_steps=20)

    n_pairs = 3000
    g_tr = torch.Generator().manual_seed(101)
    z_tr = torch.randn(n_pairs, 2, generator=g_tr)
    with torch.no_grad():
        x_teacher_tr = sample_flow_euler(teacher, z_tr, n_steps=20)

    step_counts = [2, 3, 4]
    results = {
        "steps": step_counts,
        "fp16_mse": [],
        "ptq4_mse": [],
        "qat4_mse": [],
        "fp16_w1": [],
        "ptq4_w1": [],
        "qat4_w1": [],
    }

    for n_steps in step_counts:
        # Distill a few-step student from teacher ODE pairs
        torch.manual_seed(SEED + n_steps)
        student = copy.deepcopy(teacher)
        student.set_quant(0)
        opt_s = torch.optim.Adam(student.parameters(), lr=2.5e-3)
        for _ in range(320):
            b_idx = torch.randint(0, n_pairs, (256,))
            pred = sample_flow_euler(student, z_tr[b_idx], n_steps=n_steps)
            loss = F.mse_loss(pred, x_teacher_tr[b_idx])
            opt_s.zero_grad()
            loss.backward()
            opt_s.step()

        # Evaluate FP16
        student.eval()
        student.set_quant(16)
        with torch.no_grad():
            y_fp16 = sample_flow_euler(student, z_eval, n_steps=n_steps)
            fp16_mse = F.mse_loss(y_fp16, x_teacher_eval).item()
            fp16_w1 = sliced_w1(y_fp16, x_gt)

        # Evaluate 4-bit PTQ (direct W4A4 fake quantization, no fine-tuning)
        student_ptq = copy.deepcopy(student)
        student_ptq.set_quant(4)
        with torch.no_grad():
            y_ptq = sample_flow_euler(student_ptq, z_eval, n_steps=n_steps)
            ptq_mse = F.mse_loss(y_ptq, x_teacher_eval).item()
            ptq_w1 = sliced_w1(y_ptq, x_gt)

        # Fine-tune with 4-bit QAT (STE distillation against FP student outputs)
        student_qat = copy.deepcopy(student)
        student_qat.train()
        student_qat.set_quant(4)
        with torch.no_grad():
            student.set_quant(0)
            y_fp_tr = sample_flow_euler(student, z_tr, n_steps=n_steps)

        opt_q = torch.optim.Adam(student_qat.parameters(), lr=1.5e-3)
        for _ in range(240):
            b_idx = torch.randint(0, n_pairs, (256,))
            pred_q = sample_flow_euler(student_qat, z_tr[b_idx], n_steps=n_steps)
            loss_q = F.mse_loss(pred_q, y_fp_tr[b_idx])
            opt_q.zero_grad()
            loss_q.backward()
            opt_q.step()

        student_qat.eval()
        with torch.no_grad():
            y_qat = sample_flow_euler(student_qat, z_eval, n_steps=n_steps)
            qat_mse = F.mse_loss(y_qat, x_teacher_eval).item()
            qat_w1 = sliced_w1(y_qat, x_gt)

        results["fp16_mse"].append(round(fp16_mse, 5))
        results["ptq4_mse"].append(round(ptq_mse, 5))
        results["qat4_mse"].append(round(qat_mse, 5))
        results["fp16_w1"].append(round(fp16_w1, 5))
        results["ptq4_w1"].append(round(ptq_w1, 5))
        results["qat4_w1"].append(round(qat_w1, 5))

    return results


# ===========================================================================
# Plotting (Pure English labels, 300 dpi, clean publication style)
# ===========================================================================
def setup_mpl():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_exposure_bias_and_kv(exp_bias: dict, kv_data: dict, out_path: str):
    setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))

    # --- Panel A: Exposure Bias Drift ---
    ax = axes[0]
    c = exp_bias["chunks"]
    ax.plot(c, exp_bias["teacher_forcing_drift"], "-o", ms=3.5, lw=2.0, color="#c0392b", label="Teacher Forcing")
    ax.plot(c, exp_bias["diffusion_forcing_drift"], "-s", ms=3.2, lw=1.8, color="#d97706", label="Diffusion Forcing")
    ax.plot(c, exp_bias["self_forcing_drift"], "-^", ms=3.5, lw=2.1, color="#2563eb", label="Self-Forcing (On-Policy)")
    ax.axvline(exp_bias["train_chunks"], color="#475569", ls=":", lw=1.4)
    ymax = max(
        max(exp_bias["teacher_forcing_drift"]),
        max(exp_bias["diffusion_forcing_drift"]),
        max(exp_bias["self_forcing_drift"]),
    ) * 1.18
    ax.set_ylim(0, ymax)
    ax.text(
        exp_bias["train_chunks"] + 0.6,
        ymax * 0.28,
        f"Train horizon\n({exp_bias['train_chunks']} chunks)",
        fontsize=8.2,
        color="#475569",
        va="center",
    )
    ax.set_title("(a) Autoregressive Rollout Drift")
    ax.set_xlabel("Generated Chunk Index")
    ax.set_ylabel("Mean L2 Drift vs Ground Truth")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel B: KV Cache Memory ---
    ax = axes[1]
    kc = kv_data["chunks"]
    ax.plot(kc, kv_data["full_kv_gb"], "-", lw=2.2, color="#c0392b", label="Full Causal KV Cache")
    ax.plot(kc, kv_data["rolling_kv_gb"], "-", lw=2.2, color="#059669", label="Rolling Window (4) + 1 Sink")
    ax.fill_between(kc, kv_data["rolling_kv_gb"], kv_data["full_kv_gb"], color="#c0392b", alpha=0.07)
    ax.annotate(
        f"Constant {kv_data['rolling_kv_gb'][-1]:.2f} GB",
        xy=(45, kv_data["rolling_kv_gb"][44]),
        xytext=(24, kv_data["full_kv_gb"][-1] * 0.28),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
        fontsize=8.5,
        color="#059669",
        fontweight="bold",
    )
    ax.set_title("(b) KV Cache Memory Scaling (BF16)")
    ax.set_xlabel("Total Generated Chunks")
    ax.set_ylabel("KV Cache Memory (GB)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel C: Per-Chunk Attention FLOPs ---
    ax = axes[2]
    ax.plot(kc, kv_data["full_attn_tflops"], "-", lw=2.2, color="#c0392b", label="Full Causal Attention")
    ax.plot(kc, kv_data["rolling_attn_tflops"], "-", lw=2.2, color="#2563eb", label="Rolling Window (4) + 1 Sink")
    ax.fill_between(kc, kv_data["rolling_attn_tflops"], kv_data["full_attn_tflops"], color="#c0392b", alpha=0.07)
    ax.annotate(
        f"Capped at {kv_data['rolling_attn_tflops'][-1]:.2f} TFLOPs",
        xy=(45, kv_data["rolling_attn_tflops"][44]),
        xytext=(20, kv_data["full_attn_tflops"][-1] * 0.30),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.2),
        fontsize=8.5,
        color="#2563eb",
        fontweight="bold",
    )
    ax.set_title("(c) Per-Chunk Attention Compute (2 Steps)")
    ax.set_xlabel("Total Generated Chunks")
    ax.set_ylabel("Attention Compute (TFLOPs / Chunk)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cfg_and_quant(cfg_data: dict, quant_data: dict, out_path: str):
    setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # --- Panel A: Multi-Condition CFG vs Distilled Latency ---
    ax = axes[0]
    steps = cfg_data["steps"]
    l3 = cfg_data["latency_ms"]["cfg_3way_multicond"]
    l2 = cfg_data["latency_ms"]["cfg_2way"]
    l1 = cfg_data["latency_ms"]["cfg_1way_distilled"]

    ax.plot(steps, l3, "-o", ms=4.5, lw=2.1, color="#c0392b", label="3-Way Multi-Cond CFG (3 NFE/step)")
    ax.plot(steps, l2, "-s", ms=4.0, lw=1.8, color="#d97706", label="2-Way Standard CFG (2 NFE/step)")
    ax.plot(steps, l1, "-^", ms=4.8, lw=2.2, color="#2563eb", label="CFG-Distilled / DMD (1 NFE/step)")

    ax.scatter([40], [l3[-1]], s=65, color="#c0392b", zorder=5)
    ax.annotate(
        f"40-step 3-way\n(120 NFE, {l3[-1]:.1f} ms)",
        xy=(40, l3[-1]),
        xytext=(22, l3[-1] * 0.84),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
        fontsize=8.4,
        color="#c0392b",
        fontweight="bold",
    )
    ax.scatter([2], [l1[1]], s=65, color="#2563eb", zorder=5)
    ax.annotate(
        f"2-step DMD\n(2 NFE, {l1[1]:.2f} ms)",
        xy=(2, l1[1]),
        xytext=(19, l3[-1] * 0.05),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.2, connectionstyle="arc3,rad=-0.12"),
        fontsize=8.4,
        color="#2563eb",
        fontweight="bold",
        va="bottom",
    )
    ax.set_title("(a) Denoising Steps vs Measured Latency (Mini-DiT CPU)")
    ax.set_xlabel("Denoising Steps per Chunk")
    ax.set_ylabel("Measured Chunk Latency (ms)")
    ax.set_xlim(0, 43)
    ax.set_ylim(0, l3[-1] * 1.14)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel B: FP16 vs 4-bit PTQ vs 4-bit QAT Few-Step Error ---
    ax = axes[1]
    s_labels = [f"{s} Steps" for s in quant_data["steps"]]
    x_pos = np.arange(len(s_labels))
    w = 0.25

    b1 = ax.bar(x_pos - w, quant_data["fp16_mse"], width=w, color="#2563eb", label="FP16 Baseline")
    b2 = ax.bar(x_pos, quant_data["ptq4_mse"], width=w, color="#c0392b", label="4-bit PTQ (W4A4)")
    b3 = ax.bar(x_pos + w, quant_data["qat4_mse"], width=w, color="#059669", label="4-bit QAT (W4A4 + STE)")

    ymax = max(quant_data["ptq4_mse"]) * 1.25
    ax.set_ylim(0, ymax)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + ymax * 0.018,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax.set_title("(b) Few-Step Flow Matching: FP16 vs 4-bit PTQ vs QAT")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(s_labels)
    ax.set_xlabel("Sampling Steps")
    ax.set_ylabel("Reconstruction MSE vs 20-Step Teacher")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# Main
# ===========================================================================
def main():
    t_start = time.perf_counter()

    exp_bias = run_exposure_bias_exp()
    kv_data = run_kv_cache_scaling()
    cfg_data = run_cfg_latency_exp()
    quant_data = run_quant_fewstep_exp()

    fig1_path = os.path.join(ASSET_DIR, "exposure_bias_and_kv.png")
    fig2_path = os.path.join(ASSET_DIR, "cfg_dmd_and_quant.png")
    plot_exposure_bias_and_kv(exp_bias, kv_data, fig1_path)
    plot_cfg_and_quant(cfg_data, quant_data, fig2_path)

    elapsed = round(time.perf_counter() - t_start, 2)
    payload = {
        "runtime_sec": elapsed,
        "exposure_bias": exp_bias,
        "kv_cache_scaling": kv_data,
        "cfg_latency": cfg_data,
        "quant_fewstep": quant_data,
    }
    json_path = os.path.join(ASSET_DIR, "fast_video_exp.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Done in {elapsed:.2f}s")
    print(
        f"Chunk 24 drift -> TF: {exp_bias['teacher_forcing_drift'][-1]:.4f}, "
        f"DF: {exp_bias['diffusion_forcing_drift'][-1]:.4f}, "
        f"SF: {exp_bias['self_forcing_drift'][-1]:.4f}"
    )
    print(
        f"Chunk 60 KV -> Full: {kv_data['full_kv_gb'][-1]:.2f} GB ({kv_data['full_attn_tflops'][-1]:.2f} TFLOPs), "
        f"Rolling+Sink: {kv_data['rolling_kv_gb'][-1]:.2f} GB ({kv_data['rolling_attn_tflops'][-1]:.2f} TFLOPs)"
    )
    print(
        f"Latency -> 40-step 3-way: {cfg_data['latency_ms']['cfg_3way_multicond'][-1]:.2f} ms, "
        f"2-step 1-way: {cfg_data['latency_ms']['cfg_1way_distilled'][1]:.2f} ms"
    )
    print(
        f"2-step MSE -> FP16: {quant_data['fp16_mse'][0]:.5f}, "
        f"PTQ4: {quant_data['ptq4_mse'][0]:.5f}, QAT4: {quant_data['qat4_mse'][0]:.5f}"
    )
    print(
        f"4-step MSE -> FP16: {quant_data['fp16_mse'][-1]:.5f}, "
        f"PTQ4: {quant_data['ptq4_mse'][-1]:.5f}, QAT4: {quant_data['qat4_mse'][-1]:.5f}"
    )


if __name__ == "__main__":
    main()
