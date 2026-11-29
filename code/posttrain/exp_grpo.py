"""Experiments for the GRPO post. Run after pretrain.py and exp.py noisy (which writes sft_noisy.pt):
    python exp_grpo.py main     # GRPO on the SFT model trained on noisy demos; compare with DPO / RFT; ablations
    python exp_grpo.py reason   # sum of three numbers: SFT with two answer styles, then GRPO with an outcome reward
    python exp_grpo.py figs     # figures for the post
Results go to $RUNS (default /tmp/posttrain) and, for the figures, ../../assets/grpo/.
"""
import copy
import json
import os
import random
import shutil
import sys

import torch

import reason
import toy
from common import RUNS, Timer, load, save
from grpo import train_grpo
from sft import chat_eval, make_sft_data, train_sft

ASSETS = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "grpo")
TEST = toy.held_out()
EXCLUDE = {(k, a) for k, a, _ in TEST}
TEST3 = reason.held_out()
EXCLUDE3 = {a for _, a, _ in TEST3}


def dump(name, obj):
    json.dump(obj, open(os.path.join(RUNS, name), "w"), indent=1)


def sample_tasks(rng, P):
    out = []
    while len(out) < P:
        k, a, ans = toy.sample_task(rng)
        if (k, a) not in EXCLUDE:
            out.append((k, a, ans, toy.question(rng, k, a)))
    return out


def evaluate(model):
    return {f"T{T}": chat_eval(model, TEST, temperature=T) for T in (0.0, 1.0)}


def run_main():
    tm = Timer()
    path = os.path.join(RUNS, "grpo_results.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    sft = load("sft_noisy.pt")
    res["sft"] = evaluate(sft)
    print("sft_noisy", {T: round(r["all"], 3) for T, r in res["sft"].items()}, tm(), flush=True)

    def quick(model):
        return round(chat_eval(model, TEST, temperature=1.0)["all"], 4)

    base = dict(steps=60, P=32, G=8, lr=2e-5, beta=0.04)
    runs = {
        "grpo": {},
        "grpo_b0": dict(beta=0.0),
        "grpo_nostd": dict(scale="mean"),
        "reinforce": dict(scale="no_baseline"),
        "grpo_G2": dict(P=128, G=2),
        "grpo_hi": dict(lr=2e-4),                 # 10x learning rate: here the ratio moves and clipping / KL matter
        "grpo_hi_b0": dict(lr=2e-4, beta=0.0),
    }
    only = os.environ.get("ONLY")
    if only:
        runs = {k: runs[k] for k in only.split(",")}
    for name, kw in runs.items():
        cfg = {**base, **kw}
        torch.manual_seed(0)
        model = copy.deepcopy(sft)
        hist = train_grpo(model, sft, sample_tasks, log_every=5, eval_fn=quick, eval_every=10, **cfg)
        r = evaluate(model)
        print(name, cfg, {T: round(x["all"], 3) for T, x in r.items()},
              {k: r["T1.0"][k] for k in ("add", "reverse", "sort")}, tm(), flush=True)
        res[name] = {**r, "hist": hist, "config": cfg}
        dump("grpo_results.json", res)


def run_reason():
    tm = Timer()
    res = {}
    if os.path.exists(os.path.join(RUNS, "sft_add3b.pt")):
        sft = load("sft_add3b.pt")
    else:
        # stage 1: the three chat skills plus the new task (half of the demos step by step, half direct)
        torch.manual_seed(0)
        sft = load("base.pt")
        data = make_sft_data(5000, seed=1, exclude=EXCLUDE) + reason.sft_data(3000, seed=5, exclude=EXCLUDE3)
        random.Random(0).shuffle(data)
        train_sft(sft, data, steps=800)
        save(sft, "sft_add3.pt")
        # stage 2: more demos of the new task only; after stage 1 the model still could not copy the third number
        torch.manual_seed(0)
        train_sft(sft, reason.sft_data(20000, seed=9, exclude=EXCLUDE3), steps=500, lr=3e-4)
        save(sft, "sft_add3b.pt")
    for T in (0.0, 1.0):
        res[f"sft_T{T}"] = reason.evaluate(sft, TEST3, temperature=T)
    print("sft_add3", res, tm(), flush=True)

    def quick(model):
        return {k: round(v, 4) for k, v in reason.evaluate(model, TEST3, temperature=1.0).items()}

    torch.manual_seed(0)
    model = copy.deepcopy(sft)
    hist = train_grpo(model, sft, lambda rng, P: reason.tasks_for_rl(rng, P, EXCLUDE3), steps=60, P=32, G=8,
                      lr=2e-5, beta=0.04, reward_fn=reason.reward, max_new=64, log_every=5,
                      eval_fn=quick, eval_every=5)
    res["grpo_hist"] = hist
    for T in (0.0, 1.0):
        res[f"grpo_T{T}"] = reason.evaluate(model, TEST3, temperature=T)
    rng = random.Random(7)
    res["examples"] = []
    from common import generate
    from sft import chat_prompt
    for _, a, ans in TEST3[:6]:
        q = rng.choice(reason.Q3).format(*a)
        for name, m in (("sft", sft), ("grpo", model)):
            o = generate(m, [chat_prompt(q)], max_new=64, stop=toy.END)[0]
            res["examples"].append({"model": name, "q": q, "reply": toy.decode(o), "ans": ans})
    print({k: v for k, v in res.items() if k != "grpo_hist"}, tm(), flush=True)
    dump("reason_results.json", res)


def figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(ASSETS, exist_ok=True)
    res = json.load(open(os.path.join(RUNS, "grpo_results.json")))
    dpo = json.load(open(os.path.join(RUNS, "noisy_results.json")))
    rs = json.load(open(os.path.join(RUNS, "reason_results.json")))
    blue, red, gray, green, amber, purple = "#2f5d8a", "#b5651d", "#667085", "#3f7a4f", "#98a2b3", "#7a4f9a"

    def style(ax, xlabel):
        ax.set_xlabel(xlabel)
        ax.grid(alpha=.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # 1. test accuracy (T = 1) during GRPO, with the DPO / RFT results of the previous post as reference lines
    fig, ax = plt.subplots(figsize=(7.5, 4), dpi=150)
    for name, label, c in [("grpo", "GRPO (G = 8, β = 0.04)", blue), ("grpo_b0", "GRPO, β = 0", green),
                           ("grpo_nostd", "GRPO without std scaling", amber), ("grpo_G2", "GRPO, G = 2", purple),
                           ("reinforce", "no baseline (raw reward)", red),
                           ("grpo_hi", "GRPO, lr ×10", "#1f9e89"), ("grpo_hi_b0", "GRPO, lr ×10, β = 0", "#c2185b")]:
        if name not in res:
            continue
        pts = [(h["step"], h["test"]) for h in res[name]["hist"] if "test" in h]
        ax.plot(*zip(*pts), color=c, lw=2, marker="o", ms=3, label=label)
    for key, label, ls in [("sft", "SFT on noisy demos (start)", "--"), ("rft", "RFT (previous post)", ":"),
                           ("dpo_b0.5", "DPO β = 0.5 (previous post)", "-.")]:
        y = (dpo[key]["T1.0"]["all"])
        ax.hlines(y, 0, 61, color=gray, lw=1, ls=ls)
        ax.text(61.5, y, label, color=gray, fontsize=8, va="center")
    ax.set_xlim(0, 84)
    ax.set_ylabel("test accuracy, sampled at T = 1")
    style(ax, "GRPO step (32 prompts × G replies)")
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.33, 0.06))
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "grpo_test.png"))

    # 2. reasoning experiment: share of step-by-step replies, accuracy, reply length
    h = [x for x in rs["grpo_hist"] if "test" in x]
    steps = [x["step"] for x in h]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), dpi=150)
    axs[0].plot(steps, [x["test"]["steps_frac"] for x in h], color=blue, lw=2)
    axs[0].set_title("share of step-by-step replies", fontsize=10)
    axs[0].set_ylim(0, 1.02)
    axs[1].plot(steps, [x["test"]["acc"] for x in h], color=green, lw=2, label="all replies")
    axs[1].plot(steps, [x["test"]["acc_steps"] for x in h], color=blue, lw=1.5, ls="--", label="step-by-step")
    axs[1].plot(steps, [x["test"]["acc_direct"] for x in h], color=red, lw=1.5, ls="--", label="direct")
    axs[1].set_title("test accuracy (T = 1)", fontsize=10)
    axs[1].set_ylim(0, 1.02)
    axs[1].legend(frameon=False, fontsize=8)
    axs[2].plot(steps, [x["test"]["len"] for x in h], color=gray, lw=2)
    axs[2].set_title("mean reply length (tokens)", fontsize=10)
    for ax in axs:
        style(ax, "GRPO step")
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "reason_curves.png"))
    for f in ("grpo_results.json", "reason_results.json"):
        shutil.copy(os.path.join(RUNS, f), ASSETS)


if __name__ == "__main__":
    {"main": run_main, "reason": run_reason, "figs": figs}[sys.argv[1]]()
