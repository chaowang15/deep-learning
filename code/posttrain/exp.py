"""Experiments for the SFT + DPO post. Run after pretrain.py:
    python exp.py sft      # base model in chat format, SFT, and the two ablations (no prompt mask, no <|end|>)
    python exp.py dpo      # on-policy pairs from the SFT model; DPO, DPO + SFT term, beta 0.5, overtrained DPO, RFT
    python exp.py figs     # figures for the post
Results go to $RUNS (default /tmp/posttrain) and, for the figures, ../../assets/sft-dpo/.
"""
import copy
import json
import os
import sys

import torch

import toy
from common import RUNS, Timer, fact_accuracy, load, qa_accuracy, save
from dpo import encode_pair, make_pairs, ref_logprobs, train_dpo
from sft import chat_eval, collate, make_sft_data, sft_loss, train_sft

ASSETS = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "sft-dpo")
TEST = toy.held_out()
EXCLUDE = {(k, a) for k, a, _ in TEST}


def dump(name, obj):
    json.dump(obj, open(os.path.join(RUNS, name), "w"), indent=1)


def run_sft():
    tm, res = Timer(), {}
    base = load("base.pt")
    res["base_fact"] = fact_accuracy(base, TEST)
    res["base_qa"] = qa_accuracy(base, TEST)
    print("base model, raw facts:", res["base_fact"], " plain Q/A:", res["base_qa"])
    print("base model, chat format:")
    res["base"] = chat_eval(base, TEST, show=1)
    print(res["base"], tm())
    for name, kw in [("sft", {}), ("no_mask", {"mask_prompt": False}), ("no_end", {"add_end": False})]:
        torch.manual_seed(0)
        model = copy.deepcopy(base)
        data = make_sft_data(5000, seed=1, exclude=EXCLUDE, **kw)
        hist = train_sft(model, data, steps=600)
        r = chat_eval(model, TEST, show=1)
        print(name, {k: round(v, 3) for k, v in r.items()}, tm(), flush=True)
        res[name] = {**r, "hist": hist}
        if name == "sft":
            save(model, "sft.pt")
    dump("sft_results.json", res)


def run_dpo():
    tm, res = Timer(), {}
    sft = load("sft.pt")
    for T in (0.0, 1.0):
        res[f"sft_T{T}"] = chat_eval(sft, TEST, temperature=T)
    print("sft", res["sft_T0.0"]["all"], res["sft_T1.0"]["all"], tm())
    cache = os.path.join(RUNS, "pairs.json")
    if os.path.exists(cache):
        pairs, stats = json.load(open(cache))
    else:
        pairs, stats = make_pairs(sft, 12000, 4, seed=2, exclude=EXCLUDE)
        json.dump([pairs, stats], open(cache, "w"))
    stats["by_kind"] = {k: sum(p["kind"] == k for p in pairs) for k in ("add", "reverse", "sort")}
    print("pairs", stats, tm(), flush=True)
    res["pair_stats"] = stats
    res["pair_examples"] = pairs[:8]
    enc = [encode_pair(p) for p in pairs]
    ref_w, ref_l = ref_logprobs(sft, enc)

    def evaluate(model):
        return {f"T{T}": chat_eval(model, TEST, temperature=T) for T in (0.0, 1.0)}

    def quick(model):
        return chat_eval(model, TEST)["all"]

    B = 32
    epoch = max(1, len(enc) // B)
    runs = {
        "dpo": dict(beta=0.1, lr=2e-5, steps=2 * epoch),
        "dpo_sft": dict(beta=0.1, lr=2e-5, steps=2 * epoch, alpha=1.0),
        "dpo_b0.5": dict(beta=0.5, lr=2e-5, steps=2 * epoch),
        "dpo_long": dict(beta=0.1, lr=1e-4, steps=20 * epoch),
    }
    for name, kw in runs.items():
        torch.manual_seed(0)
        model = copy.deepcopy(sft)
        hist = train_dpo(model, enc, ref_w, ref_l, B=B, log_every=max(1, epoch // 4), eval_fn=quick,
                         eval_every=max(1, kw["steps"] // 8), **kw)
        r = evaluate(model)
        print(name, kw, r["T0.0"]["all"], r["T1.0"]["all"], {k: r["T1.0"][k] for k in ("add", "reverse", "sort")},
              tm(), flush=True)
        res[name] = {**r, "hist": hist, "config": kw}
        if name == "dpo":
            save(model, "dpo.pt")

    # baseline: SFT on the chosen replies only (rejection-sampling fine-tuning), same lr and steps
    torch.manual_seed(0)
    model = copy.deepcopy(sft)
    hist = train_sft(model, [w for w, _ in enc], steps=2 * epoch, B=B, lr=2e-5, log_every=max(1, epoch // 4))
    r = evaluate(model)
    print("rft", r["T0.0"]["all"], r["T1.0"]["all"], {k: r["T1.0"][k] for k in ("add", "reverse", "sort")}, tm(),
          flush=True)
    res["rft"] = {**r, "hist": hist}
    dump("dpo_results.json", res)


def run_noisy():
    """Main DPO experiment: SFT on demonstrations of which 25% contain a one-character mistake,
    then on-policy pairs from that model; DPO vs RFT, plus an over-trained DPO."""
    tm, res = Timer(), {}
    if os.environ.get("ONLY"):
        sft = load("sft_noisy.pt")
    else:
        torch.manual_seed(0)
        sft = copy.deepcopy(load("base.pt"))
        res["sft_hist"] = train_sft(sft, make_sft_data(5000, seed=1, exclude=EXCLUDE, noise=0.25), steps=600)
        save(sft, "sft_noisy.pt")

    def evaluate(model):
        return {f"T{T}": chat_eval(model, TEST, temperature=T) for T in (0.0, 1.0)}

    if not os.environ.get("ONLY"):
        res["sft"] = evaluate(sft)
        print("sft_noisy", {T: round(r["all"], 3) for T, r in res["sft"].items()}, tm(), flush=True)
    pairs, stats = make_pairs(sft, 3000, 4, seed=2, exclude=EXCLUDE)
    stats["by_kind"] = {k: sum(p["kind"] == k for p in pairs) for k in ("add", "reverse", "sort")}
    print("pairs", stats, tm(), flush=True)
    for p in pairs[:6]:
        print("   ", p)
    res["pair_stats"], res["pair_examples"] = stats, pairs[:8]
    enc = [encode_pair(p) for p in pairs]
    ref_w, ref_l = ref_logprobs(sft, enc)

    def quick(model):
        return chat_eval(model, TEST, temperature=1.0)["all"]

    B = 32
    epoch = max(1, len(enc) // B)
    runs = {
        "dpo": dict(beta=0.1, lr=5e-5, steps=2 * epoch),
        "dpo_b0.5": dict(beta=0.5, lr=5e-5, steps=2 * epoch),
        "dpo_sft": dict(beta=0.1, lr=5e-5, steps=2 * epoch, alpha=1.0),
        "dpo_long": dict(beta=0.1, lr=1e-4, steps=10 * epoch),
    }
    only = os.environ.get("ONLY")                  # e.g. ONLY=dpo_sft to add one run to an existing result file
    if only:
        runs = {only: runs[only]}
        res = json.load(open(os.path.join(RUNS, "noisy_results.json")))
    for name, kw in runs.items():
        torch.manual_seed(0)
        model = copy.deepcopy(sft)
        hist = train_dpo(model, enc, ref_w, ref_l, B=B, log_every=max(1, epoch // 4), eval_fn=quick,
                         eval_every=max(1, kw["steps"] // 10), **kw)
        r = evaluate(model)
        print(name, kw, {T: round(x["all"], 3) for T, x in r.items()}, {k: r["T1.0"][k] for k in ("add", "reverse", "sort")},
              tm(), flush=True)
        res[name] = {**r, "hist": hist, "config": kw}
    if only:
        dump("noisy_results.json", res)
        return
    torch.manual_seed(0)
    model = copy.deepcopy(sft)
    hist = train_sft(model, [w for w, _ in enc], steps=2 * epoch, B=B, lr=5e-5, log_every=max(1, epoch // 4))
    r = evaluate(model)
    print("rft", {T: round(x["all"], 3) for T, x in r.items()}, {k: r["T1.0"][k] for k in ("add", "reverse", "sort")},
          tm(), flush=True)
    res["rft"] = {**r, "hist": hist}
    dump("noisy_results.json", res)


def figs():
    """Figures for the post, from the main experiment (noisy demonstrations)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(ASSETS, exist_ok=True)
    res = json.load(open(os.path.join(RUNS, "noisy_results.json")))
    blue, red, gray, green, amber = "#2f5d8a", "#b5651d", "#667085", "#3f7a4f", "#98a2b3"

    def style(ax, xlabel):
        ax.set_xlabel(xlabel)
        ax.grid(alpha=.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # 1. training metrics of DPO (beta 0.1)
    h = [r for r in res["dpo"]["hist"] if "reward_acc" in r]
    st = [r["step"] for r in h]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), dpi=150)
    axs[0].plot(st, [r["reward_chosen"] for r in h], color=blue, lw=2, label="chosen")
    axs[0].plot(st, [r["reward_rejected"] for r in h], color=red, lw=2, label="rejected")
    axs[0].axhline(0, color=gray, lw=.8)
    axs[0].set_title("implicit reward  β·log(π/π_ref)", fontsize=10)
    axs[1].plot(st, [r["logp_chosen"] for r in h], color=blue, lw=2, label="chosen")
    axs[1].plot(st, [r["logp_rejected"] for r in h], color=red, lw=2, label="rejected")
    axs[1].set_title("log π_θ(y | x) of the reply", fontsize=10)
    axs[2].plot(st, [r["reward_acc"] for r in h], color=gray, lw=2)
    axs[2].set_ylim(0, 1.02)
    axs[2].set_title("reward accuracy  (r̂_w > r̂_l)", fontsize=10)
    for ax in axs:
        style(ax, "DPO step (batch 32)")
    axs[0].legend(frameon=False)
    axs[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "dpo_curves.png"))

    # 2. test accuracy (temperature 1) during training, x in epochs over the preference pairs
    n_pairs = res["pair_stats"]["pairs"]
    fig, ax = plt.subplots(figsize=(7.5, 4), dpi=150)
    for name, label, c in [("dpo", "DPO, β = 0.1", blue), ("dpo_b0.5", "DPO, β = 0.5", green),
                           ("dpo_sft", "DPO + chosen SFT term (eq. 9)", amber),
                           ("dpo_long", "DPO, β = 0.1, lr ×2, 10 epochs", red)]:
        pts = [(r["step"] * 32 / n_pairs, r["test"]) for r in res[name]["hist"] if "test" in r]
        pts = [p for p in pts if p[0] <= 2.05] if name != "dpo_long" else pts
        ax.plot(*zip(*pts), color=c, lw=2, marker="o", ms=3, label=label)
    ax.axhline(res["sft"]["T1.0"]["all"], color=gray, lw=1, ls="--")
    ax.text(2.08, res["sft"]["T1.0"]["all"] - .035, "SFT on noisy demos (start)", color=gray, fontsize=9, ha="right")
    ax.axhline(res["rft"]["T1.0"]["all"], color=gray, lw=1, ls=":")
    ax.text(0.02, res["rft"]["T1.0"]["all"] + .012, "RFT after 2 epochs", color=gray, fontsize=9)
    ax.set_xlim(0, 2.1)
    ax.set_ylim(0.2, 0.95)
    ax.set_ylabel("test accuracy, sampled at T = 1")
    style(ax, "epochs over the 1898 preference pairs")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "dpo_test.png"))
    for name in ("sft_results.json", "dpo_results.json", "noisy_results.json"):
        json.dump(json.load(open(os.path.join(RUNS, name))), open(os.path.join(ASSETS, name), "w"), indent=1)


if __name__ == "__main__":
    {"sft": run_sft, "dpo": run_dpo, "noisy": run_noisy, "figs": figs}[sys.argv[1]]()
