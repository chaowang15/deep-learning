"""Evaluate the distilled consistency model on FashionMNIST against the teacher's Euler sampler (CPU, ~3 min).

Needs /tmp/cm_cd.pt (cd_fmnist.py), /tmp/unet_cont.pt (teacher), /tmp/fmnist_clf.pt (code/dit/classifier.py).
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, torch
from cd_fmnist import load_teacher, consistency_fn, OUT, ROOT
sys.path.insert(0, str(ROOT / "dit"))
from eval_figs import frechet, Classifier, load_fmnist, sample  # noqa: E402

# FIG_LANG=en writes English versions of the figures that have Chinese labels, as <name>-en.png.
FIG_EN = os.environ.get("FIG_LANG") == "en"


def tr(zh, en):
    return en if FIG_EN else zh


def figpath(name):
    return os.path.join(OUT, name.replace(".png", "-en.png") if FIG_EN else name)

plt.rcParams["font.family"] = ["DejaVu Sans", "WenQuanYi Zen Hei"]
torch.set_num_threads(4)


@torch.no_grad()
def cm_sample(net, eps, y, taus=()):
    x = consistency_fn(net, eps, torch.ones(len(eps)), y)
    for tau in taus:
        z = torch.randn_like(x)
        x = consistency_fn(net, (1 - tau) * x + tau * z, torch.full((len(eps),), tau), y)
    return x.clamp(-1, 1)


if __name__ == "__main__":
    tag = os.environ.get("TAG", "cd")
    clf = Classifier(); clf.load_state_dict(torch.load("/tmp/fmnist_clf.pt")); clf.eval()
    xt, _ = load_fmnist("test"); xt = xt * 2 - 1
    with torch.no_grad():
        ref = clf.features(xt).numpy()
    teacher = load_teacher()
    student = load_teacher()
    ck = torch.load(f"/tmp/cm_{tag}.pt"); student.load_state_dict(ck["target"]); student.eval()
    torch.manual_seed(0)
    eps = torch.randn(1000, 1, 28, 28); labels = torch.arange(1000) % 10
    def score(xs):
        with torch.no_grad():
            return {"acc": float((clf(xs).argmax(1) == labels).float().mean()), "fd": frechet(clf.features(xs).numpy(), ref)}
    res, grids = {}, {}
    for n in [1, 2, 4, 8, 50]:
        xs = torch.cat([sample(teacher, eps[i:i + 500], labels[i:i + 500], n, 1.0) for i in (0, 500)])
        res[f"teacher_euler_{n}"] = score(xs); grids[("teacher", n)] = xs[:40]
        print("teacher", n, res[f"teacher_euler_{n}"], flush=True)
    taus = {1: (), 2: (0.5,), 4: (0.75, 0.5, 0.25)}
    for k, tt in taus.items():
        torch.manual_seed(1)
        xs = cm_sample(student, eps, labels, tt)
        res[f"cm_{k}"] = score(xs); grids[("cm", k)] = xs[:40]
        print("cm", k, res[f"cm_{k}"], flush=True)
    # where the one-step student lands relative to the teacher's 50-step ODE endpoint (same noise)
    t50 = torch.cat([sample(teacher, eps[i:i + 500], labels[i:i + 500], 50, 1.0) for i in (0, 500)])
    with torch.no_grad():
        one = cm_sample(student, eps, labels)
        e1 = torch.cat([sample(teacher, eps[i:i + 500], labels[i:i + 500], 1, 1.0) for i in (0, 500)])
    res["l2_to_teacher50"] = {"cm_1": float((one - t50).flatten(1).norm(dim=1).mean()),
                              "teacher_euler_1": float((e1 - t50).flatten(1).norm(dim=1).mean())}
    print(res["l2_to_teacher50"])
    json.dump(res, open(OUT / f"eval_{tag}.json", "w"), indent=1)

    fig, axs = plt.subplots(2, 3, figsize=(10.5, 3.9))
    for ax, key, title in [(axs[0, 0], ("teacher", 1), tr("教师 Euler 1 步", "Teacher Euler, 1 step")),
                           (axs[0, 1], ("teacher", 2), tr("教师 Euler 2 步", "Teacher Euler, 2 steps")),
                           (axs[0, 2], ("teacher", 50), tr("教师 Euler 50 步", "Teacher Euler, 50 steps")), (axs[1, 0], ("cm", 1), tr("一致性模型 1 步", "Consistency model, 1 step")),
                           (axs[1, 1], ("cm", 2), tr("一致性模型 2 步", "Consistency model, 2 steps")), (axs[1, 2], ("cm", 4), tr("一致性模型 4 步", "Consistency model, 4 steps"))]:
        g = grids[key].view(4, 10, 28, 28).permute(0, 2, 1, 3).reshape(112, 280)
        ax.imshow((g + 1) / 2, cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
        r = res[f"teacher_euler_{key[1]}" if key[0] == "teacher" else f"cm_{key[1]}"]
        ax.set_title(tr(f"{title}（FD {r['fd']:.1f}）", f"{title} (FD {r['fd']:.1f})"), fontsize=10)
    plt.tight_layout(); plt.savefig(figpath("fmnist_samples.png"), dpi=120); plt.close()
