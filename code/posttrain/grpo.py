"""GRPO: rollouts with a checkable reward, group-relative advantages, the clipped policy-gradient loss
with a KL penalty to a frozen reference model, and the training loop."""
import math
import random

import torch
import torch.nn.functional as F

import toy
from common import generate
from sft import IGNORE, chat_prompt, collate


def rollout(model, tasks, G, reward_fn, temperature=1.0, max_new=40, seed=0):
    """Sample G replies for every prompt. tasks: list of (kind, args, ans, question).
    Returns the training examples (input, labels) with the prompt masked, the rewards (P*G,),
    and the decoded replies. A reply that never produced <|end|> is kept as it is (no <|end|> added)."""
    prompts = [chat_prompt(t[3]) for t in tasks for _ in range(G)]
    outs = generate(model, prompts, max_new=max_new, temperature=temperature, stop=toy.END, seed=seed)
    examples, rewards, replies = [], [], []
    for i, (p, o) in enumerate(zip(prompts, outs)):
        kind, args, ans, _ = tasks[i // G]
        ended = bool(o) and o[-1] == toy.END
        reply = toy.decode(o[:-1] if ended else o)
        rewards.append(reward_fn(kind, args, ans, reply, ended))
        replies.append(reply)
        ids = p + o
        labels = [IGNORE] * (len(p) - 1) + ids[len(p):]      # learn only the sampled reply tokens
        examples.append((ids[:-1], labels))
    return examples, torch.tensor(rewards, dtype=torch.float), replies


def correct_reward(kind, args, ans, reply, ended):
    """Outcome reward: 1 if the reply ends its turn and the final answer is right, else 0."""
    return float(ended and toy.is_correct(kind, args, ans, reply))


def group_advantages(r, G, scale="std", eps=1e-4):
    """Eq. (GRPO advantage): within each group of G replies to the same prompt, subtract the group mean;
    scale='std' also divides by the group std (GRPO), scale='mean' keeps only the mean (Dr. GRPO),
    scale='no_baseline' uses the raw reward (REINFORCE without a baseline)."""
    g = r.view(-1, G)
    if scale == "no_baseline":
        return r.clone()
    a = g - g.mean(1, keepdim=True)
    if scale == "std":
        a = a / (g.std(1, keepdim=True) + eps)
    return a.view(-1)


def token_logprobs(model, X, Y):
    """log pi(y_t | x, y_<t) for every label position; 0 where the label is IGNORE."""
    logits, _ = model(X)
    logp = F.log_softmax(logits.float(), dim=-1)
    tok = torch.gather(logp, 2, Y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return tok * (Y != IGNORE)


def grpo_loss(logp, old_logp, ref_logp, adv, mask, clip=0.2, beta=0.04, agg="seq"):
    """Clipped surrogate (PPO) with a per-token KL penalty (k3 estimator), eq. (GRPO loss).
    logp/old_logp/ref_logp/mask: (N, T); adv: (N,), one advantage per reply, shared by its tokens.
    agg='seq': average over the tokens of each reply, then over replies (GRPO paper);
    agg='token': average over all reply tokens of the batch (DAPO / Dr. GRPO)."""
    ratio = torch.exp(logp - old_logp)
    A = adv.unsqueeze(1)
    surr = torch.min(ratio * A, torch.clamp(ratio, 1 - clip, 1 + clip) * A)
    d = ref_logp - logp
    kl = torch.exp(d) - d - 1                        # >= 0, unbiased estimate of KL(pi || ref)
    per_tok = -(surr - beta * kl) * mask
    if agg == "seq":
        loss = (per_tok.sum(1) / mask.sum(1).clamp(min=1)).mean()
    else:
        loss = per_tok.sum() / mask.sum()
    with torch.no_grad():
        n = mask.sum()
        clipped = ((ratio - 1).abs() > clip).float() * mask
        stats = {"kl": ((kl * mask).sum() / n).item(), "clip_frac": (clipped.sum() / n).item()}
    return loss, stats


def train_grpo(model, ref, sample_tasks, steps=100, P=32, G=8, lr=1e-5, beta=0.04, clip=0.2,
               scale="std", agg="seq", n_minibatch=2, reward_fn=correct_reward, max_new=40, seed=0,
               log_every=10, eval_fn=None, eval_every=None):
    """One step = sample P prompts x G replies with the current policy, compute advantages, then
    n_minibatch gradient updates over those samples (the later minibatches are slightly off-policy,
    which is what the ratio and the clipping are for). The reference model stays frozen."""
    rng = random.Random(seed)
    opt = model.configure_optimizers(0.0, lr)
    ref.eval()
    hist = []
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr * min(1, (step + 1) / 10)
        tasks = sample_tasks(rng, P)
        examples, r, replies = rollout(model, tasks, G, reward_fn, max_new=max_new, seed=seed * 100003 + step)
        adv = group_advantages(r, G, scale)
        X, Y = collate(examples)
        mask = (Y != IGNORE).float()
        with torch.no_grad():
            model.eval()
            old = token_logprobs(model, X, Y)
            refl = token_logprobs(ref, X, Y) if beta > 0 else old
        model.train()
        perm = torch.randperm(len(examples), generator=torch.Generator().manual_seed(step))
        for idx in perm.chunk(n_minibatch):
            lp = token_logprobs(model, X[idx], Y[idx])
            loss, st = grpo_loss(lp, old[idx], refl[idx], adv[idx], mask[idx], clip, beta, agg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        g = r.view(-1, G)
        m = {"reward": r.mean().item(), "solved_groups": ((g.std(1) == 0) & (g[:, 0] == 1)).float().mean().item(),
             "zero_groups": ((g.std(1) == 0) & (g[:, 0] == 0)).float().mean().item(),
             "len": mask.sum(1).mean().item(), **st}
        if eval_fn is not None and (step % eval_every == 0 or step == steps - 1):
            m["test"] = eval_fn(model)
        if step % log_every == 0 or step == steps - 1 or "test" in m:
            hist.append({"step": step, **m})
            print(f"  grpo step {step} reward {m['reward']:.3f} all-right {m['solved_groups']:.2f} "
                  f"all-wrong {m['zero_groups']:.2f} kl {m['kl']:.4f} clip {m['clip_frac']:.3f} len {m['len']:.1f}"
                  + (f" test {m['test']}" if "test" in m else ""), flush=True)
    return hist
