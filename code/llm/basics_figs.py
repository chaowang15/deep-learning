"""Figures for the LLM-basics post, from assets/llm-basics/basics_results.json."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(__file__), "../../assets/llm-basics")
r = json.load(open(os.path.join(OUT, "basics_results.json")))
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
for f in ["PingFang SC", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei"]:
    if any(f in x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
V = [e["vocab"] for e in r["e1"]]; tpc = [e["tok_per_char"] for e in r["e1"]]
ax[0].plot(V, tpc, "o-", color="#2a6fdb"); ax[0].set_xscale("log", base=2)
for v, y in zip(V, tpc): ax[0].annotate(f"{y:.2f}", (v, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
ax[0].set_xlabel("vocab size"); ax[0].set_ylabel("tokens per character (val)"); ax[0].set_title("BPE: bigger vocab, shorter sequences")
for tok, c in [("byte", "#98a2b3"), ("bpe1024", "#e0662b")]:
    rows = [e for e in r["e2"] if e["tok"] == tok]
    n = [e["n"] for e in rows]
    ax[1].plot(n, [e["train_bpc"] for e in rows], "--", color=c, label=f"{tok} train")
    ax[1].plot(n, [e["val_bpc"] for e in rows], "o-", color=c, label=f"{tok} val")
ax[1].set_xlabel("n (context = n-1 tokens)"); ax[1].set_ylabel("bits per character")
ax[1].set_title("n-gram LMs: more context overfits"); ax[1].legend(fontsize=9, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "bpe_ngram.png"), dpi=150)
print("saved")
