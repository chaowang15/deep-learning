"""Why 3DGS scores ~6 dB below NeRF on the synthetic scene: the ground truth is aliased.

scene.py shades one ray through each pixel centre, so every colour / depth edge is a hard
staircase. NeRF also casts one ray per pixel centre and can copy it; a 3DGS splat is at least
~0.55 px wide (the 0.3 px^2 dilation, section 4.4) and draws smooth edges. Two checks:

    python aliasing.py diag --device cuda        # trained full models (ckpt/full.pt, ../nerf/ckpt/full.pt)
    python aliasing.py make                      # aa_work/data/scene.pt: same poses, 4x4-supersampled images
    python aliasing.py train gs full no_densify --device cuda
    python aliasing.py train nerf full --device cuda
    python aliasing.py fig                       # -> assets/3dgs/aliasing_diag.png

diag: train vs test PSNR, share of squared error on edge pixels, PSNR after a small blur, PSNR
against the supersampled GT. train: retrain on the supersampled ("anti-aliased") images with all
settings unchanged. Results: ../../assets/3dgs/aliasing.json; ckpts / data under aa_work/ (not in git).
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "nerf"), os.path.join(HERE, "..", "geom3d")]
import train_gs  # noqa: E402
import nerf      # noqa: E402
import scene     # noqa: E402

SCENE = os.path.join(HERE, "..", "nerf", "data", "scene.pt")
WORK = os.path.join(HERE, "aa_work")
AA_SCENE = os.path.join(WORK, "data", "scene.pt")
OUT = os.path.join(HERE, "..", "..", "assets", "3dgs")
RES = os.path.join(OUT, "aliasing.json")
N_SUB = 4


def supersample(K, c2w, W, H, n=N_SUB):
    """Mean of n x n stratified sub-pixel rays per pixel: the box-filtered pixel integral."""
    acc = torch.zeros(H, W, 3, dtype=torch.float64)
    for i in range(n):
        for j in range(n):
            rows = torch.arange(H, dtype=torch.float64) + (i + 0.5) / n
            cols = torch.arange(W, dtype=torch.float64) + (j + 0.5) / n
            v, u = torch.meshgrid(rows, cols, indexing="ij")
            d = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
            d = F.normalize(d @ c2w[:3, :3].T.double(), dim=-1)
            col, _ = scene.render(c2w[:3, 3].double().expand_as(d).reshape(-1, 3), d.reshape(-1, 3))
            acc += col.reshape(H, W, 3)
    return (acc / n ** 2).float()


def psnr(a, b, mask=None):
    e = ((a - b) ** 2).mean(-1)
    return (-10 * torch.log10((e[mask] if mask is not None else e).mean())).item()


def blur(img, sigma):
    r = int(math.ceil(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    t = img.permute(2, 0, 1)[:, None]
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    t = F.conv2d(F.pad(t, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return t[:, 0].permute(1, 2, 0)


def edge_mask(img, depth):
    """Pixels next to a colour jump > 0.1, a depth jump > 0.05 or an object / background border."""
    H, W = depth.shape
    d = torch.where(torch.isfinite(depth), depth, torch.full_like(depth, 100.0))
    m = torch.zeros(H, W, dtype=torch.bool)
    for dim, (p, q) in [(0, ((0, 0, 0, 1), (0, 0, 1, 0))), (1, ((0, 1, 0, 0), (1, 0, 0, 0)))]:
        jump = ((img.diff(dim=dim).abs().amax(-1) > 0.1) | (d.diff(dim=dim).abs() > 0.05)).float()
        m |= (F.pad(jump, p) + F.pad(jump, q)) > 0
    return m


def load_models(device):
    data = torch.load(SCENE)
    gck = torch.load(os.path.join(HERE, "ckpt", "full.pt"))
    G = {k: v.to(device) for k, v in gck["gaussians"].items()}
    nck = torch.load(os.path.join(HERE, "..", "nerf", "ckpt", "full.pt"))
    model = nerf.build(nck["config"], nck["preset"]); model.load_state_dict(nck["model"]); model.to(device).eval()
    K, W, H = data["K"], data["W"], data["H"]
    bg = torch.ones(3, device=device)

    @torch.no_grad()
    def gs(c2w):
        return train_gs.render_view(G, K.float().to(device), c2w.float().to(device), W, H, gck["sh_degree"],
                                    bg, "gsplat")["image"].clamp(0, 1).cpu()

    @torch.no_grad()
    def nf(c2w):
        return nerf.render_image(model, K, c2w, W, H)[0]
    return data, {"3dgs": gs, "nerf": nf}


def diag(device):
    data, models = load_models(device)
    K, W, H, te = data["K"], data["W"], data["H"], data["test"]
    res = {m: {} for m in models}
    for m, fn in models.items():                       # can't fit, or can't generalize?
        for split in ("train", "test"):
            sp = data[split]
            res[m][f"{split}_psnr"] = sum(psnr(fn(sp["poses"][i]), sp["images"][i]) for i in range(8)) / 8
    acc = {m: {"edge": 0.0, "flat": 0.0, "blur0.5": [], "blur1.0": [], "aa": []} for m in models}
    n_edge = n_all = 0
    aa_vs_gt = []
    for c2w, gt, dep in zip(te["poses"], te["images"], te["depths"]):
        em = edge_mask(gt, dep); n_edge += em.sum().item(); n_all += em.numel()
        aa = supersample(K, c2w, W, H); aa_vs_gt.append(psnr(aa, gt))
        for m, fn in models.items():
            pr = fn(c2w); e = ((pr - gt) ** 2).mean(-1)
            acc[m]["edge"] += e[em].sum().item(); acc[m]["flat"] += e[~em].sum().item()
            acc[m]["blur0.5"].append(psnr(blur(pr, 0.5), blur(gt, 0.5)))
            acc[m]["blur1.0"].append(psnr(blur(pr, 1.0), blur(gt, 1.0)))
            acc[m]["aa"].append(psnr(pr, aa))
    mean = lambda x: sum(x) / len(x)  # noqa: E731
    for m, a in acc.items():
        res[m].update({"edge_share_of_sq_error": a["edge"] / (a["edge"] + a["flat"]),
                       "psnr_edge_pixels": -10 * math.log10(a["edge"] / n_edge),
                       "psnr_flat_pixels": -10 * math.log10(a["flat"] / (n_all - n_edge)),
                       "psnr_blur_sigma0.5": mean(a["blur0.5"]), "psnr_blur_sigma1.0": mean(a["blur1.0"]),
                       "psnr_vs_supersampled_gt": mean(a["aa"])})
    res["edge_pixel_fraction"] = n_edge / n_all
    res["supersampled_gt_vs_gt_psnr"] = mean(aa_vs_gt)
    return res


def make():
    data = torch.load(SCENE)
    K, W, H = data["K"], data["W"], data["H"]
    for split in ("train", "test"):                   # poses and pixel-centre depths unchanged
        data[split]["images"] = torch.stack([supersample(K, c, W, H) for c in data[split]["poses"]])
    os.makedirs(os.path.dirname(AA_SCENE), exist_ok=True)
    torch.save(data, AA_SCENE)
    print("saved", AA_SCENE)


def train(model, configs, device):
    os.chdir(WORK)                                   # nerf.train reads data/scene.pt, writes ckpt/ here
    out = {}
    for c in configs:
        if model == "gs":
            torch.backends.cuda.matmul.allow_tf32 = False   # train_gs.py's __main__ leaves it off
            train_gs.SCENE, train_gs.HERE = AA_SCENE, WORK
            r = train_gs.train(c, "gpu", "gsplat", device)
        else:
            r = nerf.train(c, "gpu", None, device)
        out[f"{model}_{c}"] = {k: r[k] for k in ("test_psnr", "test_psnr_each", "train_seconds", "steps")
                               if k in r} | {k: r[k] for k in ("test_ssim", "n_gaussians", "depth_err") if k in r}
    return out


def fig(device):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data, models = load_models(device)
    c2w, gt, dep = data["test"]["poses"][0], data["test"]["images"][0], data["test"]["depths"][0]
    pr = {m: fn(c2w) for m, fn in models.items()}
    err = lambda p: ((p - gt) ** 2).mean(-1).sqrt()  # noqa: E731
    ims = [gt, pr["3dgs"], pr["nerf"], err(pr["3dgs"]), err(pr["nerf"]), edge_mask(gt, dep)]
    titles = ["GT (1 ray / pixel)", "3DGS", "NeRF", "|error| 3DGS", "|error| NeRF", "edge pixels"]
    f, ax = plt.subplots(1, 6, figsize=(15, 2.8))
    for a, im, t in zip(ax, ims, titles):
        a.imshow(im, cmap=None if im.dim() == 3 else "magma", vmin=0, vmax=1 if im.dim() == 3 else 0.5)
        a.set_title(t); a.axis("off")
    f.tight_layout(); f.savefig(os.path.join(OUT, "aliasing_diag.png"), dpi=130); plt.close(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["diag", "make", "train", "fig"])
    ap.add_argument("args", nargs="*", help="train: gs|nerf followed by config names")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True     # as in nerf.py's __main__ (NeRF times and PSNR match)
    if a.cmd == "make":
        make()
    elif a.cmd == "fig":
        fig(a.device)
    else:
        upd = diag(a.device) if a.cmd == "diag" else train(a.args[0], a.args[1:], a.device)
        res = json.load(open(RES)) if os.path.exists(RES) else {}     # re-read: runs may overlap
        res.setdefault(a.cmd if a.cmd == "diag" else "supersampled", {}).update(upd)
        json.dump(res, open(RES, "w"), indent=1)
        print(json.dumps(upd, indent=1))
