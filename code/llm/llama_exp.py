"""From GPT-2 to Llama, one change at a time, on Tiny Shakespeare (BPE-1024, CPU).

usage:  python prepare_data.py shakespeare --tokenizer bpe1024      (once)
        python llama_exp.py ladder [STEPS]      # 5 cumulative variants (+2 extra seeds), ~5 min each at 600 steps
        python llama_exp.py extrap              # length extrapolation of the trained learned-pos / RoPE models
        python llama_exp.py kvcache             # generation speed with / without KV cache, cache size MHA vs GQA
Writes ../../assets/gpt2-to-llama/*.json; checkpoints go to runs/llama_exp/.
"""
import json, math, os, sys, time

import torch

from llama import Llama, LlamaConfig, count_params
from train_gpt2 import DataLoaderLite

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "shakespeare_bpe1024")
OUT = os.path.join(HERE, "..", "..", "assets", "gpt2-to-llama")
RUNS = os.path.join(HERE, "runs", "llama_exp")
os.makedirs(OUT, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
torch.set_num_threads(4)

B, T, D, L, H = 32, 128, 192, 6, 6
BASE = dict(vocab_size=1024, max_seq_len=T, n_layer=L, n_head=H, n_kv_head=H, n_embd=D, dropout=0.2)
# cumulative ladder: each row adds one Llama change to the previous row
LADDER = [
    ("GPT-2",          dict(norm="layer", pos="learned", mlp="gelu",   bias=True,  ffn_hidden=4 * D)),
    ("+ RMSNorm",      dict(norm="rms",   pos="learned", mlp="gelu",   bias=True,  ffn_hidden=4 * D)),
    ("+ RoPE",         dict(norm="rms",   pos="rope",    mlp="gelu",   bias=True,  ffn_hidden=4 * D)),
    ("+ SwiGLU",       dict(norm="rms",   pos="rope",    mlp="swiglu", bias=True,  ffn_hidden=8 * D // 3)),
    ("+ no bias, GQA", dict(norm="rms",   pos="rope",    mlp="swiglu", bias=False, ffn_hidden=8 * D // 3, n_kv_head=2)),
]


def val_loss(model, T_eval=T):
    """Mean loss over the whole validation split in non-overlapping windows of length T_eval."""
    ids = torch.from_numpy(__import__("numpy").load(os.path.join(DATA, "val_000000.npy")).astype("int64"))
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - T_eval - 1, T_eval):
            x, y = ids[i:i + T_eval][None], ids[i + 1:i + T_eval + 1][None]
            tot += model(x, y)[1].item() * T_eval; n += T_eval
    model.train()
    return tot / n


def train(name, over, steps, seed):
    torch.manual_seed(seed)
    cfg = LlamaConfig(**{**BASE, **over})
    model = Llama(cfg)
    opt = model.configure_optimizers(0.1, 1e-3)
    loader = DataLoaderLite(DATA, "train", B, T, random=True, seed=seed)
    warm, lo, hi = 50, 1e-4, 1e-3
    log = {"name": name, "seed": seed, "params": count_params(model), "steps": [], "val": []}
    t0 = time.time()
    for step in range(steps + 1):
        if step % 100 == 0:
            log["steps"].append(step); log["val"].append(val_loss(model))
            print(f"[{name} s{seed}] step {step} val {log['val'][-1]:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if step == steps:
            break
        lr = hi * (step + 1) / warm if step < warm else lo + 0.5 * (hi - lo) * (1 + math.cos(math.pi * (step - warm) / (steps - warm)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = loader.next_batch()
        loss = model(x, y)[1]
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    log["minutes"] = (time.time() - t0) / 60
    return log, model


def ladder(steps):
    res = []
    for seed in (0, 1):
        for i, (name, over) in enumerate(LADDER):
            if seed == 1 and i not in (0, len(LADDER) - 1):
                continue                                     # second seed only for the two ends
            log, model = train(name, over, steps, seed)
            torch.save({"cfg": model.cfg.__dict__, "model": model.state_dict()}, os.path.join(RUNS, f"ladder{i}_s{seed}.pt"))
            res.append(log)
            json.dump(res, open(os.path.join(OUT, "ladder.json"), "w"), indent=1)


def extrap():
    """Train length 128; evaluate at 64..512. A learned table has no row for position >= 128."""
    res = {}
    for i in (1, 2):                                         # "+ RMSNorm" (learned) and "+ RoPE"
        ck = torch.load(os.path.join(RUNS, f"ladder{i}_s0.pt"))
        cfg = LlamaConfig(**ck["cfg"])
        model = Llama(cfg); model.load_state_dict(ck["model"])
        res[LADDER[i][0]] = {}
        for Te in (64, 128, 256, 512):
            if cfg.pos == "learned" and Te > cfg.max_seq_len:
                res[LADDER[i][0]][Te] = None
                continue
            res[LADDER[i][0]][Te] = val_loss(model, Te)
        print(LADDER[i][0], res[LADDER[i][0]])
    json.dump(res, open(os.path.join(OUT, "extrap.json"), "w"), indent=1)


def kvcache():
    """A 25M-parameter Llama (random weights): time to generate 512 tokens greedily, with and without the cache."""
    res = {}
    for kv in (8, 2):
        torch.manual_seed(0)
        cfg = LlamaConfig(vocab_size=8192, max_seq_len=1024, n_layer=8, n_head=8, n_kv_head=kv,
                          n_embd=512, ffn_hidden=1376)
        model = Llama(cfg).eval()
        prompt = torch.randint(0, 8192, (1, 16))
        r = {"params": count_params(model),
             "cache_bytes_per_token_fp32": 2 * cfg.n_layer * kv * (cfg.n_embd // cfg.n_head) * 4}
        for use_cache in (True, False):
            if kv == 2 and not use_cache:
                continue
            t0 = time.time()
            out = model.generate(prompt, 512, temperature=0, use_cache=use_cache)
            r["with_cache" if use_cache else "without_cache"] = time.time() - t0
        res[f"kv_heads={kv}"] = r
        print(res)
    json.dump(res, open(os.path.join(OUT, "kvcache.json"), "w"), indent=1)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "ladder":
        ladder(int(sys.argv[2]) if len(sys.argv) > 2 else 600)
    elif what == "extrap":
        extrap()
    elif what == "kvcache":
        kvcache()


def figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = [r for r in json.load(open(os.path.join(OUT, "ladder.json"))) if r["seed"] == 0]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    colors = ["#98a2b3", "#667085", "#2f5d8a", "#b5651d", "#3f7a4f"]
    for r, c in zip(res, colors):
        ax.plot(r["steps"][1:], r["val"][1:], marker="o", ms=3, color=c, label=f"{r['name']} ({r['val'][-1]:.3f})")
    ax.set_xlabel("step"); ax.set_ylabel("validation loss (nats / token)")
    ax.grid(alpha=.3); ax.legend(frameon=False)
    ax.set_title("GPT-2 -> Llama, one change at a time (Tiny Shakespeare, BPE-1024)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "ladder.png"))


if __name__ == "__main__" and sys.argv[1] == "figs":
    figs()
