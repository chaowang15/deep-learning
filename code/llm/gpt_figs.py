"""Training-curve figure for the GPT-2 post (reads assets/gpt2-from-scratch/train_*.json)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A = os.path.join(os.path.dirname(__file__), "../../assets")
m = json.load(open(f"{A}/gpt2-from-scratch/train_main.json"))
nm = json.load(open(f"{A}/gpt2-from-scratch/train_nomask.json"))
ng = json.load(open(f"{A}/llm-basics/basics_results.json"))
best_ng = min(e["val_bpc"] for e in ng["e2"])
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def smooth(x, k=25):
    x = np.array(x); return np.convolve(x, np.ones(k) / k, mode="valid")


fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
ax[0].plot(np.arange(len(smooth(m["train"]))) + 12, smooth(m["train"]), color="#98a2b3", label="train (smoothed)")
ax[0].plot(m["steps"], m["val"], "o-", ms=3, color="#2a6fdb", label="val")
ax[0].plot(np.arange(len(smooth(nm["train"], 10))) + 5, smooth(nm["train"], 10), color="#e0662b", label="no causal mask: train")
ax[0].plot(nm["steps"], nm["val"], "s--", ms=4, color="#e0662b", label="no causal mask: val")
ax[0].axhline(6.931, color="#d0d5dd", lw=1); ax[0].text(len(m["train"]) * 0.98, 6.95, "ln 1024", ha="right", va="bottom", fontsize=9, color="#667085")
ax[0].set_xlabel("step"); ax[0].set_ylabel("loss (nats / token)"); ax[0].set_title("small GPT on Tiny Shakespeare")
ax[0].legend(fontsize=8.5, frameon=False); ax[0].set_ylim(0, 7.3)
ax[1].plot(m["steps"], m["val_bpc"], "o-", ms=3, color="#2a6fdb", label="GPT (2.9M params) val")
ax[1].axhline(best_ng, color="#e0662b", ls="--", label=f"best n-gram val ({best_ng:.2f})")
ax[1].set_xlabel("step"); ax[1].set_ylabel("bits per character"); ax[1].set_title("validation, comparable across tokenizers")
ax[1].legend(fontsize=9, frameon=False); ax[1].set_ylim(1.5, 4.6)
fig.tight_layout(); fig.savefig(f"{A}/gpt2-from-scratch/train_curve.png", dpi=150)
print("saved")
