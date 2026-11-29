"""Stage 0: pretrain a tiny Llama on raw facts (the 'base model')."""
import argparse
import json
import math
import os

import torch

import toy
from common import RUNS, Timer, fact_accuracy, make_model, save

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--B", type=int, default=64)
ap.add_argument("--T", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--d", type=int, default=192)
ap.add_argument("--L", type=int, default=4)
args = ap.parse_args()

torch.manual_seed(0)
test = toy.held_out()
text = toy.pretrain_text(400_000, seed=0, exclude={(k, a) for k, a, _ in test})
data = torch.tensor([toy.STOI[c] for c in text])  # no special tokens in raw text
model = make_model(d=args.d, L=args.L)
print(f"params {sum(p.numel() for p in model.parameters())/1e6:.2f}M, tokens {len(data)/1e6:.1f}M")
opt = model.configure_optimizers(0.1, args.lr)
log, tm = [], Timer()
for step in range(args.steps + 1):
    lr = args.lr * min(1, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
    for g in opt.param_groups:
        g["lr"] = lr
    if step % 500 == 0:
        acc = fact_accuracy(model, test)
        log.append({"step": step, **acc})
        print(step, tm(), {k: round(v, 3) for k, v in acc.items()}, flush=True)
    if step == args.steps:
        break
    model.train()
    ix = torch.randint(len(data) - args.T - 1, (args.B,))
    x = torch.stack([data[i:i + args.T] for i in ix])
    y = torch.stack([data[i + 1:i + args.T + 1] for i in ix])
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 100 == 0:
        print(f"  step {step} loss {loss.item():.4f}", flush=True)
save(model, "base.pt")
json.dump(log, open(os.path.join(RUNS, "pretrain_log.json"), "w"))
