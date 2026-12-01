"""Figures for /nerf/:  python figs.py   (after nerf.py all and pe_fit.py; plotting only, seconds)"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import nerf
from nerf import build, pixel_rays, sample_pdf, stratified, volume_render

os.chdir(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "font.sans-serif": ["WenQuanYi Zen Hei", "PingFang SC", "DejaVu Sans"]})
OUT = "../../assets/nerf/"
NAMES = [n for n in ["full", "no_pe", "no_hier", "no_viewdir"] if os.path.exists(f"ckpt/{n}.pt")]
LABEL = {"full": "完整模型", "no_pe": "无位置编码", "no_hier": "无分层采样", "no_viewdir": "无视角输入"}
COL = {"full": "#2f5d8a", "no_pe": "#d1495b", "no_hier": "#edae49", "no_viewdir": "#00798c"}
data = torch.load("data/scene.pt")
ck = {n: torch.load(f"ckpt/{n}.pt") for n in NAMES}
res = {n: json.load(open(OUT + f"{n}.json")) for n in NAMES}

# 1. test views: colour and depth, ground truth vs each setting
views = [int(v) for v in os.environ.get("VIEWS", "0,3").split(",")]
fig, ax = plt.subplots(2 * len(views), 1 + len(NAMES), figsize=(1.75 * (1 + len(NAMES)), 3.6 * len(views)))
for r, v in enumerate(views):
    gt_d = data["test"]["depths"][v].clone()
    gt_d[~torch.isfinite(gt_d)] = nerf.FAR
    lo, hi = gt_d.min().item(), nerf.FAR
    ax[2 * r, 0].imshow(data["test"]["images"][v]); ax[2 * r + 1, 0].imshow(gt_d, cmap="viridis_r", vmin=lo, vmax=hi)
    ax[2 * r, 0].set_title("真实图像" if r == 0 else "")
    for c, n in enumerate(NAMES, 1):
        rgb, dep, _ = ck[n]["renders"][v]
        ax[2 * r, c].imshow(rgb)
        ax[2 * r + 1, c].imshow(dep, cmap="viridis_r", vmin=lo, vmax=hi)
        ax[2 * r, c].set_title(LABEL[n] if r == 0 else "")
        ax[2 * r, c].set_xlabel(f"{res[n]['test_psnr_each'][v]:.1f} dB", fontsize=9)
    for a in ax[2 * r:2 * r + 2].flat:
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    ax[2 * r, 0].set_ylabel(f"测试视角 {v}：颜色"); ax[2 * r + 1, 0].set_ylabel("深度")
fig.tight_layout(); fig.savefig(OUT + "renders.png", dpi=160); plt.close(fig)

# 2. test PSNR during training
fig, ax = plt.subplots(figsize=(5.6, 3.2))
for n in NAMES:
    c = res[n]["curve"]
    ax.plot([s for s, *_ in c], [p for _, _, p, _ in c], color=COL[n], lw=1.5,
            label=f"{LABEL[n]}（{res[n]['test_psnr']:.2f} dB）")
ax.set_xlabel("训练步数"); ax.set_ylabel("测试 PSNR (dB，2 个视角)")
ax.legend(frameon=False, fontsize=8.5); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT + "curves.png", dpi=160); plt.close(fig)

# 3. one ray: coarse weights, where the fine samples go, fine weights
model = build("full", ck["full"].get("preset", "gpu")); model.load_state_dict(ck["full"]["model"]); model.eval()
N_C, N_F = model.n_c, model.n_f
v = views[0]
pi, pj = [int(round(x * data["H"])) for x in (0.5, 0.42)]   # a pixel on the sphere
o, d = pixel_rays(data["K"], data["test"]["poses"][v], data["W"], data["H"])
o, d = o[pi, pj][None].float(), d[pi, pj][None].float()
torch.manual_seed(0)
with torch.no_grad():
    t_c = stratified(1, N_C, perturb=False)
    w_c = volume_render(*model.query(model.coarse, o, d, t_c), t_c)[3]
    t_f = sample_pdf(t_c, w_c, N_F, perturb=False)
    t, _ = torch.sort(torch.cat([t_c, t_f], -1), -1)
    w_f = volume_render(*model.query(model.fine, o, d, t), t)[3]
true_t = data["test"]["depths"][v][pi, pj].item()
fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.8), sharex=True)
ax[0].bar(t_c[0], w_c[0], width=(nerf.FAR - nerf.NEAR) / N_C * 0.85, color="#9bb7d4", label="粗网络的权重 $w_i$")
ax[0].plot(t_f[0], torch.full_like(t_f[0], -0.06), "|", color="#b42318", ms=9, label=f"细采样的 {N_F} 个位置")
ax[1].bar(t[0], w_f[0], width=0.012, color="#2f5d8a", label=f"细网络的权重（全部 {N_C + N_F} 个样本）")
for a in ax:
    a.axvline(true_t, color="#667085", ls=":", lw=1)
    a.legend(frameon=False, fontsize=8.5, loc="upper right")
ax[0].text(true_t + 0.03, 0.75, f"真实表面 t = {true_t:.2f}", fontsize=8.5, color="#667085",
           transform=ax[0].get_xaxis_transform())
ax[0].set_ylim(-0.12, None); ax[1].set_xlabel("沿射线的距离 t"); ax[1].set_xlim(nerf.NEAR, nerf.FAR)
fig.tight_layout(); fig.savefig(OUT + "ray_weights.png", dpi=160); plt.close(fig)
print("ray", v, (pi, pj), "true t", true_t, "coarse peak", t_c[0, w_c[0].argmax()].item(),
      "fine peak", t[0, w_f[0].argmax()].item())

# 4. positional encoding on a 2D image
if os.path.exists("ckpt/pe_fit.pt"):
    pe = torch.load("ckpt/pe_fit.pt"); pr = json.load(open(OUT + "pe_fit.json"))
    show = [0, 4, 6, 10]
    fig = plt.figure(figsize=(11, 2.6))
    gs = fig.add_gridspec(1, len(show) + 2, width_ratios=[1] * (len(show) + 1) + [1.5])
    a = fig.add_subplot(gs[0]); a.imshow(pe["img"]); a.set_title("目标图像"); a.axis("off")
    for k, L in enumerate(show, 1):
        a = fig.add_subplot(gs[k]); a.imshow(pe["preds"][L].clamp(0, 1)); a.axis("off")
        a.set_title(f"L = {L}" + ("（无编码）" if L == 0 else ""))
        a.text(0.5, -0.08, f"留出像素 {pr[str(L)]['test_psnr']:.1f} dB", transform=a.transAxes,
               ha="center", va="top", fontsize=8.5)
    a = fig.add_subplot(gs[-1])
    Ls = [int(k) for k in pr if k.isdigit()]
    a.plot(Ls, [pr[str(L)]["train_psnr"] for L in Ls], "o-", color="#2f5d8a", label="训练像素")
    a.plot(Ls, [pr[str(L)]["test_psnr"] for L in Ls], "s-", color="#d1495b", label="留出像素")
    a.set_xlabel("频率个数 L"); a.set_ylabel("PSNR (dB)"); a.set_xticks(Ls)
    a.legend(frameon=False, fontsize=8.5); a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(OUT + "pe_fit.png", dpi=160); plt.close(fig)
print("saved", OUT)
