"""Shared pieces: the model (code/llm/llama.py), batched greedy/sampled generation, raw-fact accuracy."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "llm"))
from llama import Llama, LlamaConfig  # noqa: E402

import toy  # noqa: E402

torch.set_num_threads(os.cpu_count())
RUNS = os.environ.get("RUNS", "/tmp/posttrain")
os.makedirs(RUNS, exist_ok=True)


def make_model(d=256, L=6, heads=8, kv=8):
    cfg = LlamaConfig(vocab_size=toy.VOCAB, max_seq_len=256, n_layer=L, n_head=heads, n_kv_head=kv,
                      n_embd=d, ffn_hidden=int(8 * d / 3) // 32 * 32, tie_embeddings=True)
    return Llama(cfg)


def save(model, name, **extra):
    torch.save({"cfg": model.cfg.__dict__, "model": model.state_dict(), **extra}, os.path.join(RUNS, name))


def load(name):
    ck = torch.load(os.path.join(RUNS, name), weights_only=False)
    m = Llama(LlamaConfig(**ck["cfg"]))
    m.load_state_dict(ck["model"])
    return m


@torch.no_grad()
def generate(model, prompts, max_new=40, temperature=0.0, stop=None, seed=0):
    """prompts: list of id lists. Prompts of equal length are batched (no padding needed with a KV cache).
    Returns the generated ids of each prompt, cut after the first `stop` token (kept) if given."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    out = [None] * len(prompts)
    by_len = {}
    for i, p in enumerate(prompts):
        by_len.setdefault(len(p), []).append(i)
    for idxs in by_len.values():
        for s in range(0, len(idxs), 256):
            chunk = idxs[s:s + 256]
            x = torch.tensor([prompts[i] for i in chunk])
            y = model.generate(x, max_new, temperature=temperature, generator=g)[:, x.shape[1]:].tolist()
            for i, ids in zip(chunk, y):
                if stop is not None and stop in ids:
                    ids = ids[:ids.index(stop) + 1]
                out[i] = ids
    return out


def fact_accuracy(model, tasks):
    """Base-model skill: complete 'a+b=' / 'reverse(w)=' after a newline, compare up to the next newline."""
    prompts = [toy.encode("\n" + toy.fact(k, a, "\0").split("\0")[0]) for k, a, _ in tasks]
    outs = generate(model, prompts, max_new=12, stop=toy.STOI["\n"])
    res = {}
    for (k, a, ans), o in zip(tasks, outs):
        res.setdefault(k, []).append(toy.decode(o).rstrip("\n") == ans)
    return {k: sum(v) / len(v) for k, v in res.items()}


class Timer:
    def __init__(self):
        self.t = time.time()

    def __call__(self):
        return f"{time.time() - self.t:.0f}s"


def qa_accuracy(model, tasks, seed=0):
    """Base-model skill in the plain Q/A text format seen in pretraining (no chat template)."""
    import random
    rng = random.Random(seed)
    prompts = [toy.encode(f"\nQ: {toy.question(rng, k, a)} A: ") for k, a, _ in tasks]
    outs = generate(model, prompts, max_new=40, stop=toy.STOI["\n"])
    res = {}
    for (k, a, ans), o in zip(tasks, outs):
        res.setdefault(k, []).append(toy.is_correct(k, a, ans, toy.decode(o).rstrip("\n")))
    return {k: sum(v) / len(v) for k, v in res.items()}
