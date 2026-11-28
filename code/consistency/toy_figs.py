"""Figure for the 2-D consistency experiment (run toy_cm.py first)."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, torch
from toy_cm import OUT

plt.rcParams["font.family"] = ["DejaVu Sans", "WenQuanYi Zen Hei"]
res = json.load(open(OUT / "toy_results.json"))
S = torch.load("/tmp/cm_toy_samples.pt")
rows = [("teacher", "教师 Euler"), ("2-RF", "Reflow（2-RF）Euler"), ("CD (N=20)", "一致性蒸馏 CD"), ("CT", "一致性训练 CT")]
fig, axs = plt.subplots(len(rows), 3, figsize=(8.4, 2.9 * len(rows)))
for r, (key, name) in enumerate(rows):
    for c, k in enumerate([1, 2, 4]):
        ax = axs[r, c]
        ax.scatter(S["ref"][:, 0], S["ref"][:, 1], s=1, color="#d0d5dd")
        x = S[f"{key}|{k}"]
        ax.scatter(x[:, 0], x[:, 1], s=1.5, color="#2a6fdb", alpha=0.5)
        rk = res[f"{'teacher Euler' if key == 'teacher' else ('2-RF Euler' if key == '2-RF' else key)} {k}"]
        ax.set_title(f"{name}，{k} 步\n近模式 {100 * rk['near']:.0f}%，覆盖 {rk['modes']}/8", fontsize=9)
        ax.set_xlim(-4.5, 4.5); ax.set_ylim(-4.5, 4.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.savefig(OUT / "toy_grid.png", dpi=120); plt.close()
print("ok")
