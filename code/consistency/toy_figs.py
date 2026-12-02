"""Figure for the 2-D consistency experiment (run toy_cm.py first)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, torch
from toy_cm import OUT

# FIG_LANG=en writes English versions of the figures that have Chinese labels, as <name>-en.png.
FIG_EN = os.environ.get("FIG_LANG") == "en"


def tr(zh, en):
    return en if FIG_EN else zh


def figpath(name):
    return os.path.join(OUT, name.replace(".png", "-en.png") if FIG_EN else name)


plt.rcParams["font.family"] = ["DejaVu Sans", "WenQuanYi Zen Hei"]
res = json.load(open(OUT / "toy_results.json"))
S = torch.load("/tmp/cm_toy_samples.pt")
rows = [("teacher", tr("教师 Euler", "Teacher Euler")), ("2-RF", tr("Reflow（2-RF）Euler", "Reflow (2-RF) Euler")),
        ("CD (N=20)", tr("一致性蒸馏 CD", "Consistency distillation (CD)")), ("CT", tr("一致性训练 CT", "Consistency training (CT)"))]
fig, axs = plt.subplots(len(rows), 3, figsize=(8.4, 2.9 * len(rows)))
for r, (key, name) in enumerate(rows):
    for c, k in enumerate([1, 2, 4]):
        ax = axs[r, c]
        ax.scatter(S["ref"][:, 0], S["ref"][:, 1], s=1, color="#d0d5dd")
        x = S[f"{key}|{k}"]
        ax.scatter(x[:, 0], x[:, 1], s=1.5, color="#2a6fdb", alpha=0.5)
        rk = res[f"{'teacher Euler' if key == 'teacher' else ('2-RF Euler' if key == '2-RF' else key)} {k}"]
        ax.set_title(tr(f"{name}，{k} 步\n近模式 {100 * rk['near']:.0f}%，覆盖 {rk['modes']}/8",
                        f"{name}, {k} step{'s' if k > 1 else ''}\nnear-mode {100 * rk['near']:.0f}%, "
                        f"modes {rk['modes']}/8"), fontsize=9)
        ax.set_xlim(-4.5, 4.5); ax.set_ylim(-4.5, 4.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.savefig(figpath("toy_grid.png"), dpi=120); plt.close()
print("ok")
