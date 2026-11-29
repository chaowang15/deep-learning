"""Train a small GPT-2 on Tiny Shakespeare with the BPE-1024 tokenizer from bpe.py (CPU).

usage: python train_shakespeare.py [TAG] [STEPS]
  TAG = main     : causal model, the result reported in the post
  TAG = nomask   : same model without the causal mask (ablation)
Writes ../../assets/gpt2-from-scratch/train_<TAG>.json and /tmp/gpt_<TAG>.pt
"""
import json, math, os, pickle, sys, time

import torch

from bpe import BPE
from gpt2 import GPT, GPTConfig, count_params

TAG = sys.argv[1] if len(sys.argv) > 1 else "main"
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
DATA = os.environ.get("DATA", "/tmp/data/shakespeare.txt")
OUT = os.path.join(os.path.dirname(__file__), "../../assets/gpt2-from-scratch")
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(1337)
torch.set_num_threads(4)

# ---- data: BPE-1024 trained on the training split (cached) ----
text = open(DATA, encoding="utf-8").read()
split = int(0.9 * len(text))
cache = "/tmp/bpe1024.pkl"
if os.path.exists(cache):
    tok = pickle.load(open(cache, "rb"))
else:
    tok = BPE().train(text[:split], 1024)
    pickle.dump(tok, open(cache, "wb"))
train_ids = torch.tensor(tok.encode(text[:split]))
val_ids = torch.tensor(tok.encode(text[split:]))
n_val_chars = len(text) - split
print(f"train {len(train_ids):,} tokens, val {len(val_ids):,} tokens")

# ---- model and optimizer ----
B, T = 32, 128
cfg = GPTConfig(block_size=T, vocab_size=1024, n_layer=6, n_head=6, n_embd=192,
                dropout=0.2, causal=(TAG != "nomask"))
model = GPT(cfg)
print("parameters", f"{count_params(model):,}")
MAX_LR, MIN_LR, WARMUP = 1e-3, 1e-4, 100
opt = model.configure_optimizers(weight_decay=0.1, lr=MAX_LR)


def lr_at(step):                                   # linear warmup, then cosine decay to MIN_LR
    if step < WARMUP:
        return MAX_LR * (step + 1) / WARMUP
    r = (step - WARMUP) / max(1, STEPS - WARMUP)
    return MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (1 + math.cos(math.pi * r))


def get_batch(ids):
    ix = torch.randint(len(ids) - T - 1, (B,))
    x = torch.stack([ids[i:i + T] for i in ix])
    y = torch.stack([ids[i + 1:i + T + 1] for i in ix])   # targets: shifted by one
    return x, y


@torch.no_grad()
def val_loss():
    """Loss over the whole validation split (non-overlapping windows), as nats/token and bits/char."""
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(val_ids) - T - 1, T):
        x = val_ids[i:i + T][None]; y = val_ids[i + 1:i + T + 1][None]
        _, loss = model(x, y)
        tot += loss.item() * T; n += T
    model.train()
    nats = tot / n
    return nats, nats * len(val_ids) / n_val_chars / math.log(2)   # bpc, as in the LLM-basics post


log = {"cfg": cfg.__dict__, "params": count_params(model), "steps": [], "train": [], "val": [], "val_bpc": []}
t0 = time.time()
for step in range(STEPS + 1):
    if step % 100 == 0 or step == STEPS:
        v, bpc = val_loss()
        log["steps"].append(step); log["val"].append(v); log["val_bpc"].append(bpc)
        print(f"step {step} val {v:.3f} bpc {bpc:.3f} ({time.time() - t0:.0f}s)", flush=True)
    if step == STEPS:
        break
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = get_batch(train_ids)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # as in GPT-3 / nanoGPT
    opt.step()
    log["train"].append(loss.item())

model.eval()
samples = {}
for name, kw in {"t0.8": dict(temperature=0.8), "t1.0_p0.9": dict(temperature=1.0, top_p=0.9),
                 "t0.3": dict(temperature=0.3)}.items():
    g = torch.Generator().manual_seed(0)
    out = model.generate(torch.tensor([tok.encode("ROMEO:\n")]), 150, generator=g, **kw)
    samples[name] = tok.decode(out[0].tolist())
    print("----", name, "\n", samples[name][:400])
log["samples"] = samples
log["minutes"] = (time.time() - t0) / 60
json.dump(log, open(os.path.join(OUT, f"train_{TAG}.json"), "w"), ensure_ascii=False, indent=1)
torch.save(model.state_dict(), f"/tmp/gpt_{TAG}.pt")
print("done", log["minutes"])
