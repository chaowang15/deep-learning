"""A task where writing out intermediate steps helps: the sum of three numbers.

The base model only knows two-number addition (from pretraining). The SFT data shows the new task in
two styles, half and half:
  direct  "120 + 45 + 300 = 465."
  steps   "120 + 45 = 165. 165 + 300 = 465. The answer is 465."
Both are correct demonstrations. The reward only checks the final number, never the style, so any
shift towards one style during RL comes from which style gets the answer right more often.
Numbers are 0-499, so every partial sum is a two-number addition the base model has seen (both <= 999).
"""
import random
import re

import toy

Q3 = ["What is {0} + {1} + {2}?", "Add {0}, {1} and {2}.", "Compute {0} + {1} + {2}."]


def sample_add3(rng):
    a, b, c = (rng.randint(0, 499) for _ in range(3))
    return "add3", (a, b, c), str(a + b + c)


def answer_direct(args, ans):
    return "{0} + {1} + {2} = {ans}.".format(*args, ans=ans)


def answer_steps(args, ans):
    a, b, c = args
    return f"{a} + {b} = {a + b}. {a + b} + {c} = {ans}. The answer is {ans}."


def style(reply):
    return "steps" if "The answer is" in reply else "direct"


def final_answer(args, reply):
    """The number the reply commits to: after 'The answer is' (steps) or after the last '=' (direct)."""
    m = re.fullmatch(r".* The answer is (\d+)\.", reply) or \
        re.fullmatch(r"{0} \+ {1} \+ {2} = (\d+)\.".format(*args), reply)
    return m.group(1) if m else None


def reward(kind, args, ans, reply, ended):
    """Outcome reward only: 1 if the turn ends and the final number is right; the style is not rewarded."""
    return float(ended and final_answer(args, reply) == ans)


def held_out(seed=321, n=300):
    rng = random.Random(seed)
    return [sample_add3(rng) for _ in range(n)]


def sft_data(n, seed, exclude, p_steps=0.5):
    """n add3 demonstrations, a fraction p_steps of them in the step-by-step style."""
    from sft import build_example
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        k, a, ans = sample_add3(rng)
        if a in exclude:
            continue
        r = answer_steps(a, ans) if rng.random() < p_steps else answer_direct(a, ans)
        out.append(build_example(rng.choice(Q3).format(*a), r))
    return out


def tasks_for_rl(rng, P, exclude):
    out = []
    while len(out) < P:
        k, a, ans = sample_add3(rng)
        if a not in exclude:
            out.append((k, a, ans, rng.choice(Q3).format(*a)))
    return out


def evaluate(model, tasks, temperature=1.0, seed=0, max_new=64):
    """Accuracy overall and per style, how often each style is chosen, and the mean reply length."""
    from common import generate
    from sft import chat_prompt
    rng = random.Random(seed)
    prompts = [chat_prompt(rng.choice(Q3).format(*a)) for _, a, _ in tasks]
    outs = generate(model, prompts, max_new=max_new, temperature=temperature, stop=toy.END, seed=seed)
    n = {"direct": 0, "steps": 0}
    right = {"direct": 0, "steps": 0}
    length = 0
    for (k, a, ans), o in zip(tasks, outs):
        ended = bool(o) and o[-1] == toy.END
        reply = toy.decode(o[:-1] if ended else o)
        s = style(reply)
        n[s] += 1
        right[s] += reward(k, a, ans, reply, ended)
        length += len(o)
    N = len(tasks)
    return {"acc": (right["direct"] + right["steps"]) / N, "steps_frac": n["steps"] / N,
            "acc_direct": right["direct"] / max(1, n["direct"]), "acc_steps": right["steps"] / max(1, n["steps"]),
            "len": length / N}
