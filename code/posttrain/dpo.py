"""DPO: preference pairs from the model's own samples, sequence log-probs, the loss, and training."""
import math
import random

import torch
import torch.nn.functional as F

import toy
from common import generate
from sft import IGNORE, build_example, chat_prompt, collate


def make_pairs(model, n_prompts, k, seed, exclude, temperature=1.0):
    """On-policy pairs: sample k replies per prompt from the current model, check them,
    and pair one correct reply (chosen, y_w) with one wrong reply (rejected, y_l).
    Prompts where all k are right, or all wrong, give no pair."""
    rng = random.Random(seed)
    tasks = []
    while len(tasks) < n_prompts:
        k_, a, ans = toy.sample_task(rng)
        if (k_, a) not in exclude:
            tasks.append((k_, a, ans, toy.question(rng, k_, a)))
    prompts = [chat_prompt(q) for *_, q in tasks for _ in range(k)]
    outs = generate(model, prompts, max_new=40, temperature=temperature, stop=toy.END, seed=seed)
    pairs, stats = [], {"all_right": 0, "all_wrong": 0}
    for i, (kind, a, ans, q) in enumerate(tasks):
        good, bad = [], []
        for o in outs[i * k:(i + 1) * k]:
            ended = bool(o) and o[-1] == toy.END
            reply = toy.decode(o[:-1] if ended else o)
            (good if ended and toy.is_correct(kind, a, ans, reply) else bad).append((reply, ended))
        if good and bad:
            w, l = good[0], rng.choice(bad)
            pairs.append({"q": q, "kind": kind, "chosen": w[0], "rejected": l[0], "rejected_ended": l[1]})
        else:
            stats["all_right" if good else "all_wrong"] += 1
    stats["pairs"] = len(pairs)
    return pairs, stats


def encode_pair(p):
    """Both replies share the prompt; each becomes an SFT-style (input, labels) with the prompt masked.
    A rejected reply that never produced <|end|> is scored without one (it is what the model did)."""
    w = build_example(p["q"], p["chosen"])
    l = build_example(p["q"], p["rejected"], add_end=p["rejected_ended"])
    return w, l


def seq_logprob(model, X, Y):
    """log pi(y | x) for every row: the sum of the log-probabilities of the reply tokens.
    X, Y come from collate(); positions with label IGNORE (prompt, padding) contribute 0."""
    logits, _ = model(X)
    logp = F.log_softmax(logits.float(), dim=-1)
    mask = Y != IGNORE
    tok = torch.gather(logp, 2, Y.clamp(min=0).unsqueeze(-1)).squeeze(-1)   # clamp: IGNORE is not a valid index
    return (tok * mask).sum(-1)


def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta):
    """Eq. (DPO). r_w, r_l are the implicit rewards beta * log(pi / ref)."""
    r_w = beta * (pi_w - ref_w)
    r_l = beta * (pi_l - ref_l)
    loss = -F.logsigmoid(r_w - r_l).mean()
    return loss, {"reward_chosen": r_w.mean().item(), "reward_rejected": r_l.mean().item(),
                  "reward_acc": (r_w > r_l).float().mean().item(), "margin": (r_w - r_l).mean().item(),
                  "logp_chosen": pi_w.mean().item(), "logp_rejected": pi_l.mean().item()}


@torch.no_grad()
def ref_logprobs(ref, enc, B=128):
    """The reference model is frozen, so its log-probs are computed once, before training."""
    ref.eval()
    out_w, out_l = [], []
    for s in range(0, len(enc), B):
        chunk = enc[s:s + B]
        out_w.append(seq_logprob(ref, *collate([w for w, _ in chunk])))
        out_l.append(seq_logprob(ref, *collate([l for _, l in chunk])))
    return torch.cat(out_w), torch.cat(out_l)


def train_dpo(model, enc, ref_w, ref_l, beta=0.1, steps=120, B=32, lr=5e-5, seed=0, log_every=25,
              alpha=0.0, eval_fn=None, eval_every=None):
    """alpha > 0 adds alpha * (per-token NLL of the chosen reply), eq. (9).
    eval_fn(model) -> dict is called every eval_every steps (and at the end) and stored in the history."""
    g = torch.Generator().manual_seed(seed)
    opt = model.configure_optimizers(0.0, lr)
    hist = []
    for step in range(steps):
        cur = lr * min(1, (step + 1) / 20) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for grp in opt.param_groups:
            grp["lr"] = cur
        model.train()
        idx = torch.randint(len(enc), (B,), generator=g)
        batch = [enc[i] for i in idx.tolist()]
        # chosen and rejected go through the model in one batch: one forward, same dropout/state
        X, Y = collate([w for w, _ in batch] + [l for _, l in batch])
        lp = seq_logprob(model, X, Y)
        loss, m = dpo_loss(lp[:B], lp[B:], ref_w[idx], ref_l[idx], beta)
        if alpha > 0:
            n_w = (Y[:B] != IGNORE).sum(-1)
            loss = loss + alpha * (-(lp[:B] / n_w).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if eval_fn is not None and (step % eval_every == 0 or step == steps - 1):
            m["test"] = eval_fn(model)
        if step % log_every == 0 or step == steps - 1 or "test" in m:
            hist.append({"step": step, "loss": loss.item(), **m})
            print(f"  dpo step {step} loss {loss.item():.4f} acc {m['reward_acc']:.2f} margin {m['margin']:.3f} "
                  f"logp_w {m['logp_chosen']:.2f} logp_l {m['logp_rejected']:.2f}", flush=True)
    return hist
