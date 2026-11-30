"""MoE vs dense on Tiny Shakespeare (BPE-1024, CPU), same setup as code/llm/llama_exp.py.

usage:  (once) cd ../llm && python prepare_data.py shakespeare --tokenizer bpe1024
        python moe_exp.py run NAME [STEPS]     # one run, see RUNS below; ~5-8 min each at 600 steps
        python moe_exp.py figs                 # figures from the JSON results
Writes ../../assets/moe/<NAME>.json and figures.
"""
import json, math, os, sys, time

import numpy as np
import torch

from moe import MoEConfig, MoELlama, active_params
from llama import Llama, LlamaConfig
from train_gpt2 import DataLoaderLite

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "shakespeare_bpe1024")
OUT = os.path.join(HERE, "..", "..", "assets", "moe")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(os.environ.get("THREADS", 4)))

B, T, D, L, H = 32, 128, 192, 6, 6
BASE = dict(vocab_size=1024, max_seq_len=T, n_layer=L, n_head=H, n_kv_head=H, n_embd=D, dropout=0.2, bias=False)
RUNS = {
    "dense512":  ("dense, FFN 512",                      None, dict(ffn_hidden=512)),
    "dense2048": ("dense, FFN 2048",                     None, dict(ffn_hidden=2048)),
    "moe_aux":   ("MoE 8x256 top-2, aux loss",           True, dict(n_experts=8, top_k=2, expert_hidden=256, balance="aux")),
    "moe_none":  ("MoE 8x256 top-2, no balancing",       True, dict(n_experts=8, top_k=2, expert_hidden=256, balance="none")),
    "moe_bias":  ("MoE 8x256 top-2, bias (aux-free)",    True, dict(n_experts=8, top_k=2, expert_hidden=256, balance="bias")),
    "moe_bias10": ("MoE 8x256 top-2, bias, gamma=0.01", True, dict(n_experts=8, top_k=2, expert_hidden=256, balance="bias", bias_gamma=1e-2)),
    "moe_fine":  ("MoE 15x128 top-3 + 1 shared, aux",    True, dict(n_experts=15, top_k=3, expert_hidden=128, n_shared=1, balance="aux")),
}


def evaluate(model):
    """Validation LM loss and, for MoE, the expert load per layer over the whole val split."""
    ids = torch.from_numpy(np.load(os.path.join(DATA, "val_000000.npy")).astype("int64"))
    model.eval()
    tot, n = 0.0, 0
    loads = None
    with torch.no_grad():
        for i in range(0, len(ids) - T - 1, T):
            x, y = ids[i:i + T][None], ids[i + 1:i + T + 1][None]
            tot += model(x, y)[1].item() * T; n += T
            if isinstance(model, MoELlama):
                c = torch.stack([m.last["counts"] for m in model.moe_layers()]).float()
                loads = c if loads is None else loads + c
    model.train()
    if loads is not None:
        loads = (loads / loads.sum(1, keepdim=True)).tolist()       # share of assignments per expert, per layer
    return tot / n, loads


def imbalance(loads):
    """max load / mean load, averaged over layers (1.0 = perfectly balanced)."""
    a = np.array(loads)
    return float((a.max(1) * a.shape[1]).mean())


def train(name, steps, seed=0):
    label, is_moe, over = RUNS[name]
    torch.manual_seed(seed)
    model = MoELlama(MoEConfig(**BASE, **over)) if is_moe else Llama(LlamaConfig(**BASE, **over))
    opt = model.configure_optimizers(0.1, 1e-3)
    loader = DataLoaderLite(DATA, "train", B, T, random=True, seed=seed)
    warm, lo, hi = 50, 1e-4, 1e-3
    total, active = active_params(model)
    log = {"name": name, "label": label, "params": total, "active": active, "steps": [], "val": [], "imb": [], "loads": []}
    t0 = time.time()
    for step in range(steps + 1):
        if step % 100 == 0:
            v, loads = evaluate(model)
            log["steps"].append(step); log["val"].append(v)
            if loads is not None:
                log["imb"].append(imbalance(loads)); log["loads"].append(loads)
            print(f"[{name}] step {step} val {v:.4f}" + (f" imb {log['imb'][-1]:.2f}" if loads else "")
                  + f" ({time.time() - t0:.0f}s)", flush=True)
        if step == steps:
            break
        lr = hi * (step + 1) / warm if step < warm else lo + 0.5 * (hi - lo) * (1 + math.cos(math.pi * (step - warm) / (steps - warm)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = loader.next_batch()
        _, loss = model(x, y)
        if is_moe:
            loss = loss + model.aux_loss()                      # zero for balance = "none" / "bias"
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    log["minutes"] = (time.time() - t0) / 60
    json.dump(log, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)
    return log


def figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = {n: json.load(open(os.path.join(OUT, f"{n}.json"))) for n in RUNS if os.path.exists(os.path.join(OUT, f"{n}.json"))}

    # 1. validation loss curves
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    colors = {"dense512": "#98a2b3", "dense2048": "#344054", "moe_aux": "#2a6fdb", "moe_none": "#d92d20",
              "moe_bias": "#12b76a", "moe_bias10": "#067647", "moe_fine": "#f79009"}
    for n, r in res.items():
        ax.plot(r["steps"][1:], r["val"][1:], marker="o", ms=3, color=colors[n],
                label=f"{r['label']} ({r['val'][-1]:.3f})")
    ax.set_xlabel("step"); ax.set_ylabel("validation loss"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title("Dense vs MoE (Tiny Shakespeare, BPE-1024)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "val_loss.png")); plt.close(fig)

    # 2. expert load per layer at the end: none / aux / bias
    names = [n for n in ("moe_none", "moe_aux", "moe_bias", "moe_bias10") if n in res]
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.2), dpi=150, squeeze=False,
                             gridspec_kw={"wspace": 0.12})
    for ax, n in zip(axes[0], names):
        a = np.array(res[n]["loads"][-1])
        im = ax.imshow(a, vmin=0, vmax=0.5, cmap="Blues", aspect="auto")
        ax.set_title(f"{', '.join(res[n]['label'].split(', ')[1:])}\nmax/mean {res[n]['imb'][-1]:.2f}", fontsize=9)
        ax.set_xlabel("expert")
        if n == names[0]:
            ax.set_ylabel("layer")
        ax.set_xticks(range(a.shape[1])); ax.set_yticks(range(a.shape[0]))
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                ax.text(j, i, f"{a[i, j] * 100:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if a[i, j] > 0.3 else "#202124")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="share of assignments")
    fig.savefig(os.path.join(OUT, "loads.png"), bbox_inches="tight"); plt.close(fig)

    # 3. imbalance over training
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=150)
    for n in names + [m for m in ("moe_fine",) if m in res]:
        ax.plot(res[n]["steps"], res[n]["imb"], marker="o", ms=3, color=colors[n], label=res[n]["label"])
    ax.axhline(1, color="#98a2b3", lw=1, ls="--")
    ax.set_xlabel("step"); ax.set_ylabel("max load / mean load"); ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "imbalance.png")); plt.close(fig)

    for n, r in res.items():
        print(f"{n:10s} total {r['params'] / 1e6:.2f}M active {r['active'] / 1e6:.2f}M val {r['val'][-1]:.4f}"
              + (f" imb {r['imb'][-1]:.2f}" if r["imb"] else "") + f" {r['minutes']:.1f} min")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        train(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 600)
    elif sys.argv[1] == "figs":
        figs()
