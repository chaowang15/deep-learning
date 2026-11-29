"""SFT: chat template, prompt masking, padding, and the training loop."""
import math
import random

import torch
import torch.nn.functional as F

import toy
from common import generate

IGNORE = -100                     # F.cross_entropy skips targets equal to this (its default ignore_index)


def chat_prompt(q):
    """Everything the model is given: '<|user|>' question '<|assistant|>'. The reply follows directly."""
    return toy.encode("<|user|>" + q + "<|assistant|>")


def build_example(q, a, mask_prompt=True, add_end=True):
    """One SFT example as (input ids, label ids), already shifted by one.

    ids    = prompt + reply + <|end|>
    input  = ids[:-1]            (what the model reads)
    labels = ids[1:]             (what it must predict at each position)
    Labels that fall inside the prompt are set to IGNORE, so only the reply (and <|end|>) is learned.
    """
    p = chat_prompt(q)
    r = toy.encode(a) + ([toy.END] if add_end else [])
    ids = p + r
    labels = ids[1:]
    if mask_prompt:
        labels = [IGNORE] * (len(p) - 1) + labels[len(p) - 1:]   # first kept label = first reply token
    return ids[:-1], labels


def collate(examples, pad_id=toy.END):
    """Right-pad to the longest example. Padded labels are IGNORE, so padding never enters the loss;
    with causal attention, pads after the sequence cannot change the logits of the real tokens."""
    T = max(len(x) for x, _ in examples)
    X = torch.full((len(examples), T), pad_id)
    Y = torch.full((len(examples), T), IGNORE)
    for i, (x, y) in enumerate(examples):
        X[i, :len(x)] = torch.tensor(x)
        Y[i, :len(y)] = torch.tensor(y)
    return X, Y


def sft_loss(model, X, Y):
    """Mean cross-entropy over the non-ignored labels (= reply tokens of every example in the batch)."""
    logits, _ = model(X)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), Y.reshape(-1), ignore_index=IGNORE)


def corrupt(rng, ans):
    """A plausible mistake: one character of the answer replaced (a digit by a digit, a letter by a letter)."""
    i = rng.randrange(len(ans))
    pool = "0123456789" if ans[i].isdigit() else "abcdefghijklmnopqrstuvwxyz"
    return ans[:i] + rng.choice([c for c in pool if c != ans[i]]) + ans[i + 1:]


def make_sft_data(n, seed, exclude, noise=0.0, **kw):
    """n demonstrations. With noise > 0, that fraction of the replies contains one wrong character,
    like human-written demonstrations with occasional mistakes."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        k, a, ans = toy.sample_task(rng)
        if (k, a) in exclude:
            continue
        shown = corrupt(rng, ans) if rng.random() < noise else ans
        out.append(build_example(toy.question(rng, k, a), toy.answer(k, a, shown), **kw))
    return out


def train_sft(model, data, steps=600, B=64, lr=3e-4, seed=0, log_every=100):
    g = torch.Generator().manual_seed(seed)
    opt = model.configure_optimizers(0.0, lr)
    hist = []
    for step in range(steps):
        cur = lr * min(1, (step + 1) / 50) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for grp in opt.param_groups:
            grp["lr"] = cur
        model.train()
        idx = torch.randint(len(data), (B,), generator=g).tolist()
        X, Y = collate([data[i] for i in idx])
        loss = sft_loss(model, X, Y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log_every == 0 or step == steps - 1:
            hist.append({"step": step, "loss": loss.item()})
            print(f"  sft step {step} loss {loss.item():.4f}", flush=True)
    return hist


def chat_eval(model, tasks, temperature=0.0, seed=0, max_new=40, show=0):
    """Ask every test task in chat format. Reports accuracy per skill, how often the reply has the
    expected shape, and how often the model ends its turn with <|end|>."""
    rng = random.Random(seed)
    prompts = [chat_prompt(toy.question(rng, k, a)) for k, a, _ in tasks]
    outs = generate(model, prompts, max_new=max_new, temperature=temperature, stop=toy.END, seed=seed)
    acc, fmt, stop = {}, 0, 0
    for i, ((k, a, ans), o) in enumerate(zip(tasks, outs)):
        ended = bool(o) and o[-1] == toy.END
        reply = toy.decode(o[:-1] if ended else o)
        stop += ended
        fmt += toy.extract(k, a, reply) is not None
        acc.setdefault(k, []).append(ended and toy.is_correct(k, a, ans, reply))
        if i % (len(tasks) // 3) < show:
            print(f"    {toy.decode(prompts[i])!r} -> {toy.decode(o)!r}")
    res = {k: sum(v) / len(v) for k, v in acc.items()}
    res["all"] = sum(sum(v) for v in acc.values()) / len(tasks)
    res["format"], res["stop"] = fmt / len(tasks), stop / len(tasks)
    return res
