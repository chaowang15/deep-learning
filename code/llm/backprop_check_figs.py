"""Gradient-check & memory-breakdown figures for the GPT-2 manual backprop post.

Compares hand-written NumPy backward passes (code/llm/gpt2_numpy.py) against
PyTorch autograd in float64 across every GPT-2 module, and computes exact FP32
training memory (parameters + gradients + cached activations) for GPT-2 124M
across (batch, seq_len) configurations.

Outputs:
  assets/gpt2-backprop/backprop_diag.json
  assets/gpt2-backprop/backprop_grad_and_mem.png
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from gpt2_numpy import (
    attention_backward,
    attention_forward,
    cross_entropy_backward,
    cross_entropy_forward,
    gelu_backward,
    gelu_forward,
    gpt_forward_backward,
    layernorm_backward,
    layernorm_forward,
    linear_backward,
    linear_forward,
    rel_err,
    torch_model,
)

OUT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "../../assets/gpt2-backprop"))


def run_gradient_checks():
    """Run per-module and full mini-GPT-2 float64 gradient checks vs PyTorch autograd."""
    rng = np.random.default_rng(42)
    B, T, C, h = 4, 16, 32, 4
    V = 64

    # 1. Standalone module checks
    x = rng.standard_normal((B, T, C))
    dy = rng.standard_normal((B, T, C))

    # Embedding (wte + wpe scatter-add)
    wte = rng.standard_normal((V, C))
    wpe = rng.standard_normal((T, C))
    idx = rng.integers(0, V, (B, T))
    twte = torch.tensor(wte, requires_grad=True)
    twpe = torch.tensor(wpe, requires_grad=True)
    tout_emb = twte[torch.tensor(idx)] + twpe[:T]
    tout_emb.backward(torch.tensor(dy))
    dwte = np.zeros_like(wte)
    np.add.at(dwte, idx, dy)
    dwpe = dy.sum(0)
    err_emb = max(rel_err(dwte, twte.grad.numpy()), rel_err(dwpe, twpe.grad.numpy()))

    # LayerNorm
    w_ln, b_ln = rng.standard_normal(C), rng.standard_normal(C)
    tx, tw, tb = (torch.tensor(a, requires_grad=True) for a in (x, w_ln, b_ln))
    F.layer_norm(tx, (C,), tw, tb, 1e-5).backward(torch.tensor(dy))
    _, c_ln = layernorm_forward(x, w_ln, b_ln)
    dx_ln, dw_ln, db_ln = layernorm_backward(dy, c_ln)
    err_ln = max(
        rel_err(dx_ln, tx.grad.numpy()),
        rel_err(dw_ln, tw.grad.numpy()),
        rel_err(db_ln, tb.grad.numpy()),
    )

    # Causal Attention (QKV + Softmax)
    qkv = rng.standard_normal((B, T, 3 * C))
    tqkv = torch.tensor(qkv, requires_grad=True)
    q, k, v = tqkv.split(C, dim=2)
    sp = lambda a: a.view(B, T, h, C // h).transpose(1, 2)
    ty_att = F.scaled_dot_product_attention(sp(q), sp(k), sp(v), is_causal=True)
    ty_att.transpose(1, 2).reshape(B, T, C).backward(torch.tensor(dy))
    _, c_att = attention_forward(qkv, h)
    dqkv = attention_backward(dy, c_att)
    err_att = rel_err(dqkv, tqkv.grad.numpy())

    # MLP (Linear + GELU + Linear)
    w_fc = rng.standard_normal((4 * C, C))
    b_fc = rng.standard_normal(4 * C)
    w_pr = rng.standard_normal((C, 4 * C))
    b_pr = rng.standard_normal(C)
    txm = torch.tensor(x, requires_grad=True)
    twfc, tbfc = torch.tensor(w_fc, requires_grad=True), torch.tensor(b_fc, requires_grad=True)
    twpr, tbpr = torch.tensor(w_pr, requires_grad=True), torch.tensor(b_pr, requires_grad=True)
    th1 = F.linear(txm, twfc, tbfc)
    th2 = F.gelu(th1, approximate="tanh")
    th3 = F.linear(th2, twpr, tbpr)
    th3.backward(torch.tensor(dy))
    h1, c_fc = linear_forward(x, w_fc, b_fc)
    h2, c_ge = gelu_forward(h1)
    _, c_pr = linear_forward(h2, w_pr, b_pr)
    dh2, dwpr, dbpr = linear_backward(dy, c_pr)
    dh1 = gelu_backward(dh2, c_ge)
    dxm, dwfc, dbfc = linear_backward(dh1, c_fc)
    err_mlp = max(
        rel_err(dxm, txm.grad.numpy()),
        rel_err(dwfc, twfc.grad.numpy()),
        rel_err(dbfc, tbfc.grad.numpy()),
        rel_err(dwpr, twpr.grad.numpy()),
        rel_err(dbpr, tbpr.grad.numpy()),
    )

    # LM Head + Cross-Entropy
    xf = rng.standard_normal((B, T, C))
    w_lm = rng.standard_normal((V, C))
    tgt = rng.integers(0, V, (B, T))
    txf = torch.tensor(xf, requires_grad=True)
    twlm = torch.tensor(w_lm, requires_grad=True)
    tlogits = txf @ twlm.T
    F.cross_entropy(tlogits.view(-1, V), torch.tensor(tgt).view(-1)).backward()
    logits = xf @ w_lm.T
    _, c_ce = cross_entropy_forward(logits, tgt)
    dlogits = cross_entropy_backward(c_ce)
    dxf = dlogits @ w_lm
    dwlm = dlogits.reshape(-1, V).T @ xf.reshape(-1, C)
    err_lm = max(rel_err(dxf, txf.grad.numpy()), rel_err(dwlm, twlm.grad.numpy()))

    # 2. Full mini-GPT-2 check (2 layers, 4 heads, d=32, V=64)
    cfg = dict(block_size=32, vocab_size=V, n_layer=2, n_head=h, n_embd=C, dropout=0.0)
    model, P = torch_model(cfg, seed=7)
    idx_m = rng.integers(0, V, (B, T))
    tgt_m = rng.integers(0, V, (B, T))
    _, tloss = model(torch.tensor(idx_m), torch.tensor(tgt_m))
    tloss.backward()
    loss_np, G = gpt_forward_backward(P, idx_m, tgt_m, cfg["n_layer"], cfg["n_head"])

    param_errs = {n: rel_err(G[n], p.grad.numpy()) for n, p in model.named_parameters()}
    worst_name, worst_err = max(param_errs.items(), key=lambda kv: kv[1])

    module_errors = [
        {"name": "Embedding\n(wte + wpe)", "key": "embedding", "max_rel_err": err_emb},
        {"name": "LayerNorm\n(dx, dγ, dβ)", "key": "layernorm", "max_rel_err": err_ln},
        {"name": "Causal Attn\n(QKV + Softmax)", "key": "attention", "max_rel_err": err_att},
        {"name": "MLP + GELU\n(fc + tanh + proj)", "key": "mlp_gelu", "max_rel_err": err_mlp},
        {"name": "LM Head +\nCross-Entropy", "key": "lm_head_ce", "max_rel_err": err_lm},
        {"name": "Full Mini-GPT-2\n(worst of 28)", "key": "full_gpt2", "max_rel_err": worst_err},
    ]

    return {
        "mini_gpt_cfg": cfg,
        "loss_numpy": float(loss_np),
        "loss_torch": float(tloss.item()),
        "loss_abs_diff": float(abs(loss_np - tloss.item())),
        "worst_param": worst_name,
        "worst_param_err": float(worst_err),
        "module_errors": module_errors,
        "param_errors": param_errs,
    }


def compute_gpt2_124m_memory():
    """Exact FP32 memory breakdown (GB) for GPT-2 124M across (B, T) settings.

    Follows the exact activation caches stored in gpt2_numpy.gpt_forward_backward:
      Per layer (L=12):
        - LayerNorm (ln_1, ln_2): 2 * (B*T*d + B*T)
        - Attn QKV & proj inputs: (B*T*d) [c_attn in] + 3*(B*T*d) [q,k,v] + (B*T*d) [c_proj in] = 5*B*T*d
        - Attn Softmax P:         B * h * T * T
        - MLP + GELU:             (B*T*d) [c_fc in] + 2*(B*T*4*d) [gelu x,t] + (B*T*4*d) [c_proj in] = 13*B*T*d
      Final:
        - ln_f:                   B*T*d + B*T
        - LM Head + CE probs:     B * T * V
    """
    L, d, h, V, T_max = 12, 768, 12, 50257, 1024
    # Parameter count (tied wte & lm_head)
    n_wte = V * d
    n_wpe = T_max * d
    n_per_layer = (
        4 * d                  # ln_1, ln_2 weights & biases
        + (3 * d * d + 3 * d)  # attn.c_attn
        + (d * d + d)          # attn.c_proj
        + (4 * d * d + 4 * d)  # mlp.c_fc
        + (4 * d * d + d)      # mlp.c_proj
    )
    n_lnf = 2 * d
    total_params = n_wte + n_wpe + L * n_per_layer + n_lnf

    BYTES = 4  # FP32
    GB = 1024 ** 3

    configs = [
        ("B=1\nT=256", 1, 256),
        ("B=4\nT=512", 4, 512),
        ("B=8\nT=512", 8, 512),
        ("B=8\nT=1024", 8, 1024),
    ]

    rows = []
    for label, B, T in configs:
        params_gb = total_params * BYTES / GB
        grads_gb = total_params * BYTES / GB
        attn_p_gb = (L * B * h * T * T) * BYTES / GB
        mlp_gelu_gb = (L * 13 * B * T * d) * BYTES / GB
        attn_qkv_ln_gb = (L * (5 * B * T * d + 2 * (B * T * d + B * T)) + (B * T * d + B * T)) * BYTES / GB
        lm_head_gb = (B * T * V) * BYTES / GB
        total_gb = params_gb + grads_gb + attn_p_gb + mlp_gelu_gb + attn_qkv_ln_gb + lm_head_gb
        rows.append({
            "label": label,
            "B": B,
            "T": T,
            "params_grads_gb": round(params_gb + grads_gb, 4),
            "attn_qkv_ln_gb": round(attn_qkv_ln_gb, 4),
            "mlp_gelu_gb": round(mlp_gelu_gb, 4),
            "attn_p_gb": round(attn_p_gb, 4),
            "lm_head_gb": round(lm_head_gb, 4),
            "total_gb": round(total_gb, 4),
            "act_share_pct": round(100.0 * (total_gb - params_gb - grads_gb) / total_gb, 1),
        })

    return {
        "model": "GPT-2 124M (L=12, d=768, h=12, V=50257)",
        "dtype": "FP32 (4 bytes)",
        "total_params": total_params,
        "configs": rows,
    }


def make_figure(grad_res, mem_res, out_path):
    """Render two-panel figure (300 dpi, English labels only)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#98a2b3",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # ---- Panel A: Gradient check max relative error (log scale) ----
    mods = grad_res["module_errors"]
    labels = [m["name"] for m in mods]
    errs = [max(m["max_rel_err"], 1e-17) for m in mods]
    y_pos = np.arange(len(mods))
    bar_colors = ["#2f5d8a", "#2f5d8a", "#2f5d8a", "#2f5d8a", "#2f5d8a", "#3f7a4f"]

    bars = ax1.barh(y_pos, errs, height=0.58, color=bar_colors, alpha=0.88, edgecolor="#1d3b58", linewidth=0.6)
    ax1.set_xscale("log")
    ax1.set_xlim(1e-17, 4e-13)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.axvline(2.22e-16, color="#667085", linestyle="--", linewidth=1.0, zorder=0)
    ax1.text(2.6e-16, 0.05, "fp64 eps\n(2.2e-16)", fontsize=8, color="#667085", va="top", ha="left")
    ax1.axvline(1e-14, color="#b5651d", linestyle=":", linewidth=1.1, zorder=0)
    ax1.text(1.2e-14, 0.05, "pass\n(1e-14)", fontsize=8, color="#b5651d", va="top", ha="left")

    for bar, mod, err in zip(bars, mods, errs):
        txt = "0.0 (exact)" if mod["max_rel_err"] == 0.0 else f"{err:.1e}"
        ax1.text(
            err * 1.35,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            fontsize=8.5,
            color="#202124",
            fontweight="medium",
        )

    ax1.set_xlabel("Max Relative Error vs. PyTorch Autograd (fp64, log scale)", fontsize=9.5)
    ax1.set_title("(a) Per-Module Backward Verification", fontsize=11, fontweight="bold", pad=10, color="#202124")
    ax1.grid(axis="x", linestyle="-", alpha=0.18, color="#98a2b3")

    # ---- Panel B: GPT-2 124M FP32 Memory Breakdown ----
    rows = mem_res["configs"]
    x = np.arange(len(rows))
    x_labels = [r["label"] for r in rows]

    series = [
        ("Params + Grads", [r["params_grads_gb"] for r in rows], "#667085"),
        ("Attn QKV & LN Act.", [r["attn_qkv_ln_gb"] for r in rows], "#3f7a4f"),
        ("MLP & GELU Act.", [r["mlp_gelu_gb"] for r in rows], "#2f5d8a"),
        ("Attn Softmax P  O(T²)", [r["attn_p_gb"] for r in rows], "#b5651d"),
        ("LM Head Probs (V=50k)", [r["lm_head_gb"] for r in rows], "#6a4c93"),
    ]

    bottom = np.zeros(len(rows))
    for name, vals, color in series:
        vals_arr = np.array(vals)
        ax2.bar(x, vals_arr, width=0.55, bottom=bottom, label=name, color=color, alpha=0.90, edgecolor="#ffffff", linewidth=0.5)
        bottom += vals_arr

    for i, r in enumerate(rows):
        ax2.text(
            x[i],
            r["total_gb"] + 0.3,
            f"{r['total_gb']:.1f} GB\n({r['act_share_pct']:.0f}% act.)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#202124",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=9)
    ax2.set_ylabel("Memory Footprint (GB, FP32)", fontsize=9.5)
    ax2.set_ylim(0, max(r["total_gb"] for r in rows) * 1.22)
    ax2.set_title("(b) GPT-2 124M Training Memory Breakdown", fontsize=11, fontweight="bold", pad=10, color="#202124")
    ax2.legend(loc="upper left", frameon=False, fontsize=8.3)
    ax2.grid(axis="y", linestyle="-", alpha=0.18, color="#98a2b3")

    fig.tight_layout(w_pad=2.2)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def main():
    t0 = time.time()
    grad_res = run_gradient_checks()
    mem_res = compute_gpt2_124m_memory()
    os.makedirs(OUT_DIR, exist_ok=True)

    json_path = os.path.join(OUT_DIR, "backprop_diag.json")
    png_path = os.path.join(OUT_DIR, "backprop_grad_and_mem.png")

    payload = {
        "gradient_check": grad_res,
        "memory_breakdown": mem_res,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    make_figure(grad_res, mem_res, png_path)
    elapsed = time.time() - t0
    print(f"Done in {elapsed:.2f}s")
    print(f"  JSON: {json_path}")
    print(f"  PNG:  {png_path}")
    for m in grad_res["module_errors"]:
        label = m["name"].replace("\n", " ")
        print(f"  {label:32s} max_rel_err = {m['max_rel_err']:.2e}")
    for r in mem_res["configs"]:
        label = r["label"].replace("\n", " ")
        print(f"  {label:12s} total = {r['total_gb']:5.2f} GB  (Attn P = {r['attn_p_gb']:.2f} GB, act = {r['act_share_pct']:.1f}%)")


if __name__ == "__main__":
    main()
