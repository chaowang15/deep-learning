"""Experiments for the evaluation-metrics post, on FashionMNIST (CPU, about 3 minutes).

Inception-v3 weights cannot be downloaded in the container, so the feature extractor is a small CNN
classifier trained on FashionMNIST itself (128-d penultimate features, 10-class softmax for IS).
"Generators" are simulated by degrading real images in controlled ways, so we know what each metric
should say: added noise, blur, dropped classes, low diversity, and copies of the training set.

    python metrics_exp.py          # writes results to $RUNS/metrics_results.json and figures to assets/metrics/
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

from metrics import fid, inception_score, kid, precision_recall

torch.manual_seed(0)
torch.set_num_threads(os.cpu_count())
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RUNS = os.environ.get("RUNS", "/tmp/metrics")
ASSETS = os.path.join(HERE, "..", "..", "assets", "metrics")
os.makedirs(RUNS, exist_ok=True)


def load(train):
    ds = datasets.FashionMNIST(DATA, train=train, download=False)
    return ds.data.float().div(255).unsqueeze(1), ds.targets


class Net(nn.Module):
    """Small CNN; `features` is the 128-d layer before the classifier (plays the role of Inception pool3)."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.fc = nn.Linear(64 * 7 * 7, 128)
        self.out = nn.Linear(128, 10)

    def features(self, x):
        return F.relu(self.fc(self.conv(x).flatten(1)))

    def forward(self, x):
        return self.out(self.features(x))


def train_extractor(x, y, epochs=2):
    net = Net()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(net(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def embed(net, x):
    feats, probs = [], []
    for i in range(0, len(x), 1000):
        f = net.features(x[i:i + 1000])
        feats.append(f)
        probs.append(F.softmax(net.out(f), -1))
    return torch.cat(feats).numpy(), torch.cat(probs).numpy()


def blur(x, sigma):
    r = int(3 * sigma + 0.5)
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).view(1, 1, 1, -1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.transpose(2, 3))


def main(figs_only=False):
    if figs_only:
        return figs(json.load(open(os.path.join(RUNS, "metrics_results.json"))), None)
    t0 = time.time()
    xtr, ytr = load(True)
    xte, yte = load(False)
    net = train_extractor(xtr, ytr)
    acc = (net(xte[:5000]).argmax(1) == yte[:5000]).float().mean().item()
    print(f"extractor test accuracy {acc:.3f}  {time.time() - t0:.0f}s", flush=True)

    ref_f, ref_p = embed(net, xte)                         # reference: the 10000 test images
    g = torch.Generator().manual_seed(1)
    base = torch.randperm(len(xtr), generator=g)[:5000]    # 5000 training images = a "perfect" generator
    real = xtr[base]

    sets = {"real (train images)": real}
    for s in (0.05, 0.1, 0.2, 0.4):
        sets[f"noise {s}"] = (real + s * torch.randn(real.shape, generator=g)).clamp(0, 1)
    for s in (0.5, 1.0, 1.5, 2.0):
        sets[f"blur {s}"] = blur(real, s)
    keep = torch.nonzero(ytr < 5).squeeze(1)
    sets["5 of 10 classes"] = xtr[keep[torch.randperm(len(keep), generator=g)[:5000]]]
    few = base[:50]
    sets["50 distinct images"] = xtr[few.repeat(100)] + 0.01 * torch.randn(5000, 1, 28, 28, generator=g)

    res = {"extractor_acc": acc, "sets": {}}
    ref5 = ref_f[:5000]
    for name, x in sets.items():
        f, p = embed(net, x)
        is_m, _ = inception_score(p)
        pr = precision_recall(ref5, f)
        k, _ = kid(f, ref_f, subsets=20)
        res["sets"][name] = {"fid": fid(f, ref_f), "kid": k, "is": is_m, "precision": pr[0], "recall": pr[1]}
        print(f"{name:22s} FID {res['sets'][name]['fid']:8.2f}  KID {k:.4f}  IS {is_m:5.2f}  "
              f"P {pr[0]:.3f}  R {pr[1]:.3f}", flush=True)
    res["is_reference"] = inception_score(ref_p)[0]
    print("IS of the test set", res["is_reference"])

    # sample-size bias: the same "perfect generator" (training images), different N
    res["n_bias"] = []
    perm = torch.randperm(len(xtr), generator=g)
    for n in (250, 500, 1000, 2000, 5000, 10000, 20000):
        f, _ = embed(net, xtr[perm[:n]])
        fids = [fid(f, ref_f)]
        k, ks = kid(f, ref_f, subsets=20, subset_size=min(n, 1000))
        res["n_bias"].append({"n": n, "fid": fids[0], "kid": k, "kid_std": ks})
        print(f"N = {n:6d}  FID {fids[0]:7.3f}  KID {k:.5f}", flush=True)
    json.dump(res, open(os.path.join(RUNS, "metrics_results.json"), "w"), indent=1)
    figs(res, sets)
    print(f"done {time.time() - t0:.0f}s")


def figs(res, sets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(ASSETS, exist_ok=True)
    if sets is not None:
        sample_grid(sets, plt)
    _rest(res, plt)


def sample_grid(sets, plt):
    # 1. one example image per set
    names = ["real (train images)", "noise 0.1", "noise 0.4", "blur 1.0", "blur 2.0", "5 of 10 classes",
             "50 distinct images"]
    fig, axs = plt.subplots(len(names), 8, figsize=(8, len(names) * 1.1), dpi=130)
    for r, n in enumerate(names):
        for c in range(8):
            axs[r, c].imshow(sets[n][c * 37 % len(sets[n]), 0], cmap="gray", vmin=0, vmax=1)
            axs[r, c].axis("off")
        axs[r, 0].text(-4, 14, n, ha="right", va="center", fontsize=8)
    fig.subplots_adjust(left=0.2, wspace=0.05, hspace=0.05)
    fig.savefig(os.path.join(ASSETS, "sets.png"), bbox_inches="tight")


def _rest(res, plt):
    # 2. FID / KID vs sample size
    nb = res["n_bias"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), dpi=150)
    axs[0].plot([x["n"] for x in nb], [x["fid"] for x in nb], marker="o", color="#2f5d8a", lw=2)
    axs[0].set_title("FID (biased)", fontsize=10)
    axs[1].errorbar([x["n"] for x in nb], [x["kid"] for x in nb], yerr=[x["kid_std"] for x in nb], marker="o",
                    color="#b5651d", lw=2, capsize=3)
    axs[1].axhline(0, color="#667085", lw=1, ls="--")
    axs[1].set_title("KID (unbiased), mean ± std over subsets", fontsize=10)
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlabel("number of generated samples N (real training images)")
        ax.grid(alpha=.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "sample_size.png"))
    # 3. precision vs recall per set
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    off = {"blur 0.5": (-8, 6, "right"), "5 of 10 classes": (5, -10, "left"), "noise 0.05": (-6, -12, "right"),
           "real (train images)": (-10, 7, "left"), "noise 0.4": (-7, -4, "right"), "noise 0.2": (6, -10, "left"), "blur 1.0": (6, 3, "left")}
    for n, r in res["sets"].items():
        c = "#2f5d8a" if n.startswith("noise") else "#b5651d" if n.startswith("blur") else "#3f7a4f"
        ax.scatter(r["recall"], r["precision"], s=40, color=c, zorder=3)
        dx, dy, ha = off.get(n, (5, 3, "left"))
        ax.annotate(n, (r["recall"], r["precision"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                    ha=ha)
    ax.set_xlim(-0.13, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("recall (coverage of the real data)")
    ax.set_ylabel("precision (realism of the samples)")
    ax.grid(alpha=.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "precision_recall.png"))
    import shutil
    shutil.copy(os.path.join(RUNS, "metrics_results.json"), ASSETS)


if __name__ == "__main__":
    import sys
    main(figs_only=sys.argv[1:] == ["figs"])
