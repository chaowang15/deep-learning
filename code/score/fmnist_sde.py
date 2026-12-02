"""Same trained network, different samplers: ODE vs SDE on FashionMNIST (CPU, ~20 min, no training).

Uses the flow-matching post's class-conditional Tiny U-Net continued to 7500 steps (/tmp/unet_cont.pt, made by
code/dit/train_unet_cont.py) and the small classifier /tmp/fmnist_clf.pt (code/dit/classifier.py) for scoring.

Path x_t = (1 - t) x0 + t eps. From the velocity v_hat: eps_hat = x_t + (1 - t) v_hat, score = -eps_hat / t.
Sampler family (all have the same marginals p_t), stepping t -> t - h:
    x <- x - h (v_hat + eta * eps_hat) + sqrt(2 eta t h) z        (eta = 0: probability-flow ODE = Euler = DDIM)
"""
import json, os, sys, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dit"))
from eval_figs import frechet, Classifier, load_fmnist, FlowUNet  # noqa: E402

plt.rcParams["font.family"] = ["DejaVu Sans", "WenQuanYi Zen Hei"]
torch.set_num_threads(4)
OUT = ROOT.parent / "assets" / "score-sde"

# FIG_LANG=en writes English versions of the figures that have Chinese labels, as <name>-en.png.
FIG_EN = os.environ.get("FIG_LANG") == "en"


def tr(zh, en):
    return en if FIG_EN else zh


def figpath(name):
    return os.path.join(OUT, name.replace(".png", "-en.png") if FIG_EN else name)



@torch.no_grad()
def sample_eta(model, eps, labels, n, eta):
    x = eps.clone()
    ts = torch.linspace(1.0, 0.0, n + 1)
    for i in range(n):
        t, h = float(ts[i]), float(ts[i] - ts[i + 1])
        v = model(x, torch.full((len(x),), t), labels)
        e_hat = x + (1 - t) * v                                      # eps_hat = x_t + (1 - t) v_hat
        x = x - h * (v + eta * e_hat)                                # drift: ODE velocity + Langevin pull (eta * score * t)
        if eta > 0 and i < n - 1:                                    # no noise on the last step
            x = x + (2 * eta * t * h) ** 0.5 * torch.randn_like(x)
    return x.clamp(-1, 1)


if __name__ == "__main__":
    t0 = time.time()
    clf = Classifier(); clf.load_state_dict(torch.load("/tmp/fmnist_clf.pt")); clf.eval()
    xt, _ = load_fmnist("test"); xt = xt * 2 - 1
    with torch.no_grad():
        ref = clf.features(xt).numpy()
    unet = FlowUNet(num_classes=10, in_channels=1, base_channels=48, time_dim=128)
    unet.load_state_dict(torch.load("/tmp/unet_cont.pt")["ema"]); unet.eval()
    torch.manual_seed(0)
    eps = torch.randn(1000, 1, 28, 28); labels = torch.arange(1000) % 10
    res, grids = {}, {}
    for eta in [0.0, 1.0, 2.0]:
        for n in [10, 20, 50, 100]:
            torch.manual_seed(1)
            xs = torch.cat([sample_eta(unet, eps[i:i + 500], labels[i:i + 500], n, eta) for i in (0, 500)])
            with torch.no_grad():
                r = {"acc": float((clf(xs).argmax(1) == labels).float().mean()), "fd": frechet(clf.features(xs).numpy(), ref)}
            res[f"eta{eta:g}_n{n}"] = r
            if n in (10, 100):
                grids[(eta, n)] = xs[:40]
            print(eta, n, {k: round(v, 3) for k, v in r.items()}, round(time.time() - t0), "s", flush=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT / "fmnist_results.json", "w"), indent=1)

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for eta, c in zip([0.0, 1.0, 2.0], ["#2a6fdb", "#f79009", "#d92d20"]):
        ns = [10, 20, 50, 100]
        lab = "η = 0 (PF-ODE)" if eta == 0 else f"η = {eta:g} (SDE)"
        axs[0].plot(ns, [res[f"eta{eta:g}_n{n}"]["fd"] for n in ns], "o-", color=c, label=lab)
        axs[1].plot(ns, [100 * res[f"eta{eta:g}_n{n}"]["acc"] for n in ns], "o-", color=c, label=lab)
    for ax, yl in zip(axs, [tr("特征 FD（越低越好）", "Feature FD (lower is better)"),
                         tr("类别准确率 %（越高越好）", "Class accuracy % (higher is better)")]):
        ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels([10, 20, 50, 100])
        ax.set_xlabel(tr("采样步数（= NFE）", "Sampling steps (= NFE)")); ax.set_ylabel(yl); ax.grid(alpha=0.3)
    axs[0].legend(fontsize=9)
    plt.tight_layout(); plt.savefig(figpath("fmnist_eta.png"), dpi=130); plt.close()

    fig, axs = plt.subplots(2, 2, figsize=(9, 4.4))
    for ax, key in zip(axs.flat, [(0.0, 10), (1.0, 10), (0.0, 100), (1.0, 100)]):
        g = grids[key].view(4, 10, 28, 28).permute(0, 2, 1, 3).reshape(112, 280)
        ax.imshow((g + 1) / 2, cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(("PF-ODE" if key[0] == 0 else "SDE η=1") + tr(f"，{key[1]} 步", f", {key[1]} steps"), fontsize=11)
    plt.tight_layout(); plt.savefig(figpath("fmnist_grid.png"), dpi=120); plt.close()
    print("done", round(time.time() - t0), "s")
