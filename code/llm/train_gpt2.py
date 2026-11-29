"""A complete GPT-2 training script: data loader, gradient accumulation, mixed precision,
evaluation, sampling, logging, checkpoints and resume. One file, one device (CUDA, MPS or CPU).

Data comes from prepare_data.py (a folder of uint16 .npy shards plus meta.json).

usage:
  # Tiny Shakespeare with our BPE-1024 on CPU (~20 min for 2000 steps)
  python prepare_data.py shakespeare --tokenizer bpe1024
  python train_gpt2.py --data ../data/shakespeare_bpe1024 --preset tiny --random_windows

  # GPT-2 124M on FineWeb-Edu (one RTX 3080 / A100; ~0.5M tokens per step, 19073 steps = 10B tokens)
  python prepare_data.py fineweb
  python train_gpt2.py --data ../data/fineweb_gpt2 --preset gpt2-124m --B 16 --compile

  # continue from the last checkpoint after an interruption
  python train_gpt2.py --data ... --preset ... --resume
"""
import argparse, json, math, os, pickle, time
from contextlib import nullcontext
from glob import glob

import numpy as np
import torch

from gpt2 import GPT, GPTConfig, count_params

PRESETS = {
    #                 model size                  batch per step                schedule
    "tiny":      dict(n_layer=6, n_head=6, n_embd=192, block_size=128, dropout=0.2,
                      B=32, total_batch=32 * 128, max_steps=2000, warmup=100, max_lr=1e-3),
    "gpt2-124m": dict(n_layer=12, n_head=12, n_embd=768, block_size=1024, dropout=0.0,
                      B=16, total_batch=2 ** 19, max_steps=19073, warmup=715, max_lr=6e-4),
}


# ---------------------------------------------------------------- data
class DataLoaderLite:
    """Reads the shards of one split in order and hands out (x, y) batches of B x T tokens.

    sequential (default): consecutive batches are consecutive windows of the token stream, so one
        pass over the training shards is exactly one epoch. Fine when documents are already in
        random order (FineWeb). y is x shifted by one token.
    random: each row starts at a random offset in the current shard; after len(shard) / (B*T)
        batches move on to the next shard. Needed when the text is one long ordered document
        (Tiny Shakespeare): sequential batches would all come from the same scene.
    """

    def __init__(self, data_dir, split, B, T, random=False, seed=0):
        self.B, self.T, self.random = B, T, random
        self.g = torch.Generator().manual_seed(seed)
        self.shards = sorted(glob(os.path.join(data_dir, f"{split}_*.npy")))
        assert self.shards, f"no {split} shards in {data_dir}"
        self.n_tokens = sum(len(np.load(f, mmap_mode="r")) for f in self.shards)
        self.reset()

    def reset(self, shard=0, pos=0):
        self.shard, self.pos = shard, pos
        self.tokens = torch.from_numpy(np.load(self.shards[shard]).astype(np.int64))
        assert len(self.tokens) > self.B * self.T, "shard shorter than one batch: lower B or T"

    def next_batch(self):
        B, T = self.B, self.T
        if self.random:
            ix = torch.randint(len(self.tokens) - T - 1, (B,), generator=self.g)
            x = torch.stack([self.tokens[i:i + T] for i in ix])
            y = torch.stack([self.tokens[i + 1:i + T + 1] for i in ix])
        else:
            buf = self.tokens[self.pos:self.pos + B * T + 1]
            x = buf[:-1].view(B, T)                          # inputs
            y = buf[1:].view(B, T)                           # targets: the next token at each position
        self.pos += B * T
        if self.pos + B * T + 1 > len(self.tokens):           # next shard (wrap around after the last one)
            self.reset((self.shard + 1) % len(self.shards))
        return x, y

    def state(self):
        return {"shard": self.shard, "pos": self.pos, "g": self.g.get_state()}

    def load_state(self, st):
        self.reset(st["shard"], st["pos"])
        self.g.set_state(st["g"])


def load_tokenizer(data_dir, meta):
    """Returns (encode, decode) for sampling."""
    if meta["tokenizer"] == "gpt2":
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return enc.encode_ordinary, enc.decode
    tok = pickle.load(open(os.path.join(data_dir, os.path.basename(meta["tokenizer_file"])), "rb"))
    return tok.encode, tok.decode


# ---------------------------------------------------------------- training
def lr_at(step, a):
    """Linear warmup, then cosine decay to min_lr_ratio * max_lr (GPT-3 schedule)."""
    min_lr = a.max_lr * a.min_lr_ratio
    if step < a.warmup:
        return a.max_lr * (step + 1) / a.warmup
    r = min(1.0, (step - a.warmup) / max(1, a.max_steps - a.warmup))
    return min_lr + 0.5 * (a.max_lr - min_lr) * (1 + math.cos(math.pi * r))


@torch.no_grad()
def evaluate(model, loader, iters, ctx, device):
    model.eval()
    loader.reset()                                           # the same validation tokens every time
    iters = min(iters, (loader.n_tokens - 1) // (loader.B * loader.T))   # never count a token twice
    tot = 0.0
    for _ in range(iters):
        x, y = (t.to(device) for t in loader.next_batch())
        with ctx:
            _, loss = model(x, y)
        tot += loss.item()
    model.train()
    return tot / iters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--preset", choices=PRESETS, default="tiny")
    p.add_argument("--out", default=None, help="default: code/llm/runs/<preset>")
    for k in ("B", "total_batch", "max_steps", "warmup", "block_size", "n_layer", "n_head", "n_embd"):
        p.add_argument(f"--{k}", type=int)
    p.add_argument("--max_lr", type=float)
    p.add_argument("--dropout", type=float)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=20)
    p.add_argument("--sample_every", type=int, default=1000)
    p.add_argument("--ckpt_every", type=int, default=1000)
    p.add_argument("--random_windows", action="store_true",
                   help="sample random windows (single ordered document such as Tiny Shakespeare)")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    a = p.parse_args()
    for k, v in PRESETS[a.preset].items():                   # preset values unless overridden on the command line
        if getattr(a, k, None) is None:
            setattr(a, k, v)
    a.out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", a.preset)
    os.makedirs(a.out, exist_ok=True)

    # ---- device and precision
    device = a.device or ("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")               # TF32 matmuls on Ampere and newer GPUs
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    # ---- data
    meta = json.load(open(os.path.join(a.data, "meta.json")))
    T = a.block_size
    assert a.total_batch % (a.B * T) == 0, "total_batch must be a multiple of B * T"
    grad_accum = a.total_batch // (a.B * T)
    train_loader = DataLoaderLite(a.data, "train", a.B, T, random=a.random_windows, seed=a.seed)
    val_loader = DataLoaderLite(a.data, "val", a.B, T)
    encode, decode = load_tokenizer(a.data, meta)

    # ---- model and optimizer
    vocab = meta["vocab_size"]
    vocab = (vocab + 63) // 64 * 64                          # 50257 -> 50304: friendlier for GPU kernels
    cfg = GPTConfig(block_size=T, vocab_size=vocab, n_layer=a.n_layer, n_head=a.n_head,
                    n_embd=a.n_embd, dropout=a.dropout)
    model = GPT(cfg).to(device)
    opt = model.configure_optimizers(weight_decay=a.weight_decay, lr=a.max_lr)
    start = 0
    ckpt_path = os.path.join(a.out, "ckpt.pt")
    if a.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        train_loader.load_state(ck["loader"]); start = ck["step"]
        torch.set_rng_state(ck["rng"])
        print(f"resumed from step {start}")
    raw_model = model
    if a.compile:
        model = torch.compile(model)

    print(f"device {device}, bf16 {use_bf16}, params {count_params(raw_model):,}, "
          f"{a.total_batch:,} tokens/step = {a.B} x {T} x {grad_accum} accumulation steps")
    log_file = open(os.path.join(a.out, "log.txt"), "a")

    def save(step):
        torch.save({"model": raw_model.state_dict(), "opt": opt.state_dict(), "step": step,
                    "loader": train_loader.state(), "rng": torch.get_rng_state(),
                    "cfg": cfg.__dict__, "args": vars(a)}, ckpt_path)

    def sample(step, n=200):
        raw_model.eval()
        g = torch.Generator(device=device).manual_seed(42)
        prompt = "ROMEO:\n" if meta["dataset"] == "shakespeare" else "Hello, I'm a language model,"
        idx = torch.tensor([encode(prompt)], device=device)
        out = raw_model.generate(idx, n, temperature=0.8, top_k=50, generator=g)
        raw_model.train()
        text = decode([t for t in out[0].tolist() if t < meta["vocab_size"]])
        print(f"--- sample at step {step}\n{text}\n---", flush=True)

    for step in range(start, a.max_steps + 1):
        last = step == a.max_steps
        if step % a.eval_every == 0 or last:
            v = evaluate(model, val_loader, a.eval_iters, ctx, device)
            print(f"step {step:6d} | val {v:.4f}", flush=True)
            log_file.write(f"{step} val {v:.4f}\n"); log_file.flush()
        if step > start and (step % a.ckpt_every == 0 or last):
            save(step)
        if (step > 0 and step % a.sample_every == 0) or last:
            sample(step)
        if last:
            break

        # ---- one optimizer step = grad_accum micro-batches
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(grad_accum):
            x, y = (t.to(device) for t in train_loader.next_batch())
            with ctx:                                        # bf16 forward on GPU; weights and grads stay fp32
                _, loss = model(x, y)
            loss = loss / grad_accum                         # so the summed gradient is the big-batch mean
            loss_sum += loss.item()
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        lr = lr_at(step, a)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        if step % 10 == 0:
            print(f"step {step:6d} | loss {loss_sum:.4f} | lr {lr:.2e} | norm {norm:.2f} | "
                  f"{dt * 1000:.0f} ms | {a.total_batch / dt:,.0f} tok/s", flush=True)
        log_file.write(f"{step} train {loss_sum:.4f}\n")


if __name__ == "__main__":
    main()
