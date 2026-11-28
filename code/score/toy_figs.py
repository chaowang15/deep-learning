"""Figures for the 2-D experiments (run toy_exp.py first)."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, torch
from toy_exp import OUT, DATA, TWO

plt.rcParams["font.family"] = ["DejaVu Sans", "WenQuanYi Zen Hei"]
res = json.load(open(OUT / "toy_results.json"))

# E1
d = torch.load("/tmp/score_e1.pt")
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
titles = ["真实分布（右上 0.8）", f"Langevin，精确 score（右上 {res['e1']['langevin_w_upper']:.2f}）",
          f"退火 Langevin，10 个噪声级别（右上 {res['e1']['annealed_w_upper']:.2f}）"]
for ax, k, t in zip(axs, ["true", "plain", "annealed"], titles):
    x = d[k][:3000]
    ax.scatter(x[:, 0], x[:, 1], s=2, alpha=0.4, color="#2a6fdb")
    ax.set_xlim(-9, 9); ax.set_ylim(-9, 9); ax.set_aspect("equal"); ax.set_title(t, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.subplots_adjust(top=0.9); plt.savefig(OUT / "toy_langevin.png", dpi=130); plt.close()

# E2
d = torch.load("/tmp/score_e2.pt")
fig, axs = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 1.25]})
g = torch.linspace(-8, 8, 200); gx, gy = torch.meshgrid(g, g, indexing="xy")
lp, _ = TWO.perturbed(1.0, d["sigma"]).logp_score(torch.stack([gx.flatten(), gy.flatten()], 1))
axs[0].contourf(gx, gy, lp.view(200, 200).clamp_min(-40), levels=20, cmap="Blues")
G, a, b = d["grid"], d["sg_true"], d["sg_hat"]
sc = lambda v: v / v.norm(dim=1, keepdim=True).clamp_min(1e-6) * v.norm(dim=1, keepdim=True).clamp(max=12) ** 0.5
axs[0].quiver(G[:, 0], G[:, 1], *sc(a).T, color="#667085", angles="xy", scale=45, width=0.004, label="真实 score")
axs[0].quiver(G[:, 0], G[:, 1], *sc(b).T, color="#e0662b", angles="xy", scale=45, width=0.004, label="学到的 score")
axs[0].set_aspect("equal"); axs[0].set_xticks([]); axs[0].set_yticks([]); axs[0].legend(fontsize=8, loc="upper left")
axs[0].set_title("σ = 0.3：数据附近两者重合，远处不一致", fontsize=10)
u = d["u"]
ax2 = axs[1]; ax3 = ax2.twinx()
ax2.plot(u, d["err"], color="#e0662b", label="误差 ‖ŝ − s‖（左轴）")
ax3.plot(u, d["logp"], color="#2a6fdb", alpha=0.7, label="log p_σ（右轴）")
ax2.set_yscale("log"); ax2.set_xlabel("沿对角线 (−8,−8) → (8,8) 的坐标"); ax2.set_ylabel("score 误差 ‖ŝ − s‖")
ax3.set_ylabel("log p_σ"); ax2.grid(alpha=0.3)
h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax3.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center")
ax2.set_title("密度越低，score 误差越大", fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "toy_score_error.png", dpi=130); plt.close()

# E3
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
cols = {"sde": "#e0662b", "ode": "#2a6fdb", "heun": "#12b76a", "pc": "#7a5af8"}
names = {"sde": "反向 SDE（EM）", "ode": "PF-ODE Euler", "heun": "PF-ODE Heun", "pc": "PC（EM + Langevin）"}
for ax, sde in zip(axs, ["VP", "VE"]):
    r = res["e3"][sde]
    for m in ["sde", "ode", "heun", "pc"]:
        for kind, ls in [("learned", "-"), ("true", ":")]:
            c = r["curves"][f"{kind}_{m}"]
            ax.plot([p["nfe"] for p in c], [p["sw2"] for p in c], ls, marker="o" if kind == "learned" else None,
                    ms=3, color=cols[m], label=names[m] if kind == "learned" else None)
    fm, fs = res["e3_extra"]["floor_mean"], res["e3_extra"]["floor_std"]
    ax.axhspan(fm - fs, fm + fs, color="#98a2b3", alpha=0.25, lw=0, label="两组真实样本之间（噪声水平）")
    ax.set_ylim(0.015, 3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("网络调用次数 NFE"); ax.grid(alpha=0.3)
    ax.set_title(f"{sde} SDE（实线：学到的 score；点线：精确 score）", fontsize=10)
axs[0].set_ylabel("sliced Wasserstein 距离（越低越好）"); axs[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "toy_samplers.png", dpi=130); plt.close()

# trajectories
d = torch.load("/tmp/score_paths.pt")
fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
for ax, k, t, c in [(axs[0], "sde", "反向 SDE：轨迹是随机的", "#e0662b"), (axs[1], "ode", "概率流 ODE：轨迹光滑、确定", "#2a6fdb")]:
    P = d[k]
    ax.scatter(d["ref"][:, 0], d["ref"][:, 1], s=1, color="#d0d5dd")
    k_n = 8 if k == "sde" else 25
    for j in range(k_n):
        ax.plot(P[:, j, 0], P[:, j, 1], color=c, lw=0.7, alpha=0.8)
    ax.scatter(P[-1, :k_n, 0], P[-1, :k_n, 1], s=10, color="k", zorder=3)
    ax.scatter(P[0, :k_n, 0], P[0, :k_n, 1], s=10, facecolors="none", edgecolors=c, zorder=3)
    ax.set_xlim(-4.5, 4.5); ax.set_ylim(-4.5, 4.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(t, fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "toy_paths.png", dpi=130); plt.close()
print("figs ok")
