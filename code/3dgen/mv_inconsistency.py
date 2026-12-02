"""GPU experiment for the 3D generation overview: how multi-view inconsistency becomes geometry error.

Pipeline: Zero123++ v1.2 (InstantMesh's white-background UNet) -> 6 views -> InstantMesh (large)
-> mesh. NOT RUN on the author's laptop; written against InstantMesh's run.py and src/ (2024).

    git clone https://github.com/TencentARC/InstantMesh && cd InstantMesh   # install its requirements
    python <this repo>/code/3dgen/mv_inconsistency.py gen   --inputs examples --seeds 0 1 2 3
    python <this repo>/code/3dgen/mv_inconsistency.py recon
    python <this repo>/code/3dgen/mv_inconsistency.py summary  # -> assets/3dgen-overview/mv_*.json/png

Run it from the InstantMesh root (it imports `src.*` from there). Outputs go to ./mv_exp/.
Measurements, per input image:
  views   per-view pixel std across seeds on the foreground: where the diffusion model is unsure
  reproj  render the reconstructed mesh at the 6 input cameras; PSNR and mask IoU against the
          generated view: how much of each view the reconstruction could not explain
  swap    seed-0 views with view j replaced by seed 1's view j; Chamfer distance to the seed-0
          mesh, compared with the distance between the full seed-0 and seed-1 meshes
  four    6-view vs 4-view reconstruction (InstantMesh's --view 4 uses views 0, 2, 4, 5)
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_ASSETS = os.path.join(ROOT, "assets", "3dgen-overview")
WORK = "mv_exp"
AZIMUTHS = [30, 90, 150, 210, 270, 330]          # Zero123++ v1.2 / InstantMesh camera layout
ELEVATIONS = [20, -10, 20, -10, 20, -10]


# ---------- stage 1: multi-view generation ----------
def gen(args):
    import torch
    import rembg
    from PIL import Image
    from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler
    from huggingface_hub import hf_hub_download
    from src.utils.infer_util import remove_background, resize_foreground

    pipe = DiffusionPipeline.from_pretrained("sudo-ai/zero123plus-v1.2",
                                             custom_pipeline="zero123plus",
                                             torch_dtype=torch.float16)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config,
                                                                 timestep_spacing="trailing")
    unet = hf_hub_download("TencentARC/InstantMesh", "diffusion_pytorch_model.bin")
    pipe.unet.load_state_dict(torch.load(unet, map_location="cpu"), strict=True)
    pipe = pipe.to("cuda")
    session = rembg.new_session()
    files = sorted(f for f in os.listdir(args.inputs) if f.endswith((".png", ".jpg", ".webp")))
    for f in files[:args.max_images]:
        name = os.path.splitext(f)[0]
        img = resize_foreground(remove_background(Image.open(os.path.join(args.inputs, f)),
                                                  session), 0.85)
        os.makedirs(os.path.join(WORK, name), exist_ok=True)
        img.save(os.path.join(WORK, name, "input.png"))
        for seed in args.seeds:
            g = torch.Generator("cuda").manual_seed(seed)
            out = pipe(img, num_inference_steps=args.steps, generator=g).images[0]
            out.save(os.path.join(WORK, name, f"seed{seed}.png"))     # 3x2 grid, 960 x 640
            print(name, "seed", seed)


def load_views(path):
    """(6, 3, 320, 320) float in [0, 1], same order as AZIMUTHS."""
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0      # (960, 640, 3)
    return np.stack([a[r * 320:(r + 1) * 320, c * 320:(c + 1) * 320].transpose(2, 0, 1)
                     for r in range(3) for c in range(2)])


def fg_mask(v, thr=0.97):
    """Foreground of a white-background view: any channel clearly below white."""
    return (v.min(0) < thr)


# ---------- stage 2: reconstruction ----------
class Recon:
    def __init__(self, config="configs/instant-mesh-large.yaml"):
        import torch
        from omegaconf import OmegaConf
        from huggingface_hub import hf_hub_download
        from src.utils.train_util import instantiate_from_config
        from src.utils.camera_util import get_zero123plus_input_cameras, spherical_camera_pose

        self.torch = torch
        cfg = OmegaConf.load(config)
        self.model = instantiate_from_config(cfg.model_config)
        ckpt = hf_hub_download("TencentARC/InstantMesh", "instant_mesh_large.ckpt")
        sd = torch.load(ckpt, map_location="cpu")["state_dict"]
        sd = {k[14:]: v for k, v in sd.items() if k.startswith("lrm_generator.")}
        self.model.load_state_dict(sd, strict=True)
        self.model = self.model.to("cuda").eval()
        self.model.init_flexicubes_geometry("cuda", fovy=30.0)
        self.cams = get_zero123plus_input_cameras(batch_size=1, radius=4.0).to("cuda")
        c2w = spherical_camera_pose(np.array(AZIMUTHS, float), np.array(ELEVATIONS, float), 4.0)
        self.render_cams = torch.linalg.inv(c2w).unsqueeze(0).to("cuda")   # (1, 6, 4, 4) w2c

    def __call__(self, views, idx=None):
        """views: (6, 3, 320, 320) numpy. idx: subset of views to use. Returns dict with the
        mesh (vertices, faces) and renders at all 6 input cameras."""
        torch = self.torch
        x = torch.from_numpy(views).float().unsqueeze(0).cuda()
        cams = self.cams
        if idx is not None:
            x, cams = x[:, idx], cams[:, idx]
        with torch.no_grad():
            planes = self.model.forward_planes(x, cams)
            out = self.model.forward_geometry(planes, self.render_cams, render_size=320)
            v, f, _ = self.model.extract_mesh(planes, use_texture_map=False)
        return {"v": np.asarray(v), "f": np.asarray(f),
                "img": out["img"][0].clamp(0, 1).cpu().numpy(),          # (6, 3, 320, 320)
                "mask": out["mask"][0, :, 0].cpu().numpy() > 0.5}         # (6, 320, 320)


def sample_surface(v, f, n=20000, seed=0):
    import trimesh
    pts, _ = trimesh.sample.sample_surface(trimesh.Trimesh(v, f, process=False), n, seed=seed)
    return np.asarray(pts)


def chamfer(a, b):
    from scipy.spatial import cKDTree
    return float(cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()) / 2


def psnr(a, b, m):
    mse = ((a - b) ** 2).mean(0)[m].mean() if m.any() else np.nan
    return float(10 * np.log10(1.0 / mse))


def reproj(views, r):
    rows = []
    for j in range(6):
        gm, rm = fg_mask(views[j]), r["mask"][j]
        union = (gm | rm).sum()
        rows.append({"psnr_fg": psnr(views[j], r["img"][j], gm | rm),
                     "mask_iou": float((gm & rm).sum() / union) if union else np.nan})
    return rows


def recon(args):
    rec = Recon(args.config)
    results = {}
    for name in sorted(os.listdir(WORK)):
        d = os.path.join(WORK, name)
        seeds = sorted(int(f[4:-4]) for f in os.listdir(d) if f.startswith("seed"))
        if len(seeds) < 2:
            continue
        V = {s: load_views(os.path.join(d, f"seed{s}.png")) for s in seeds}
        res = {"seeds": seeds}
        # views: foreground pixel std across seeds, per view
        stack = np.stack([V[s] for s in seeds])                     # (S, 6, 3, H, W)
        fg = np.stack([[fg_mask(V[s][j]) for j in range(6)] for s in seeds]).any(0)
        std = stack.std(0).mean(1)                                  # (6, H, W)
        res["view_std"] = [float(std[j][fg[j]].mean()) for j in range(6)]
        # full reconstructions for every seed
        meshes, res["reproj"] = {}, {}
        for s in seeds:
            r = rec(V[s])
            meshes[s] = sample_surface(r["v"], r["f"])
            res["reproj"][str(s)] = reproj(V[s], r)
        s0, s1 = seeds[0], seeds[1]
        res["cd_seed0_seed1"] = chamfer(meshes[s0], meshes[s1])
        # swap one view
        res["swap"] = []
        for j in range(6):
            mixed = V[s0].copy()
            mixed[j] = V[s1][j]
            r = rec(mixed)
            pts = sample_surface(r["v"], r["f"])
            res["swap"].append({"view": j, "azimuth": AZIMUTHS[j],
                                "cd_to_seed0": chamfer(pts, meshes[s0]),
                                "cd_to_seed1": chamfer(pts, meshes[s1]),
                                "reproj": reproj(mixed, r)})
        # 4 views vs 6 views
        r4 = rec(V[s0], idx=[0, 2, 4, 5])
        res["cd_4v_6v"] = chamfer(sample_surface(r4["v"], r4["f"]), meshes[s0])
        res["reproj_4v"] = reproj(V[s0], r4)
        results[name] = res
        np.savez_compressed(os.path.join(d, "meshes.npz"), **{str(k): v for k, v in meshes.items()})
        print(name, "view_std", np.round(res["view_std"], 3), "cd01", round(res["cd_seed0_seed1"], 4))
    gpu = rec.torch.cuda.get_device_name(0)
    with open(os.path.join(WORK, "results.json"), "w") as f:
        json.dump({"gpu": gpu, "azimuths": AZIMUTHS, "elevations": ELEVATIONS,
                   "objects": results}, f, indent=1)


# ---------- summary: json + figure for the post ----------
def summary(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Hiragino Sans GB", "DejaVu Sans"]
    en = os.environ.get("FIG_LANG") == "en"

    def tr(zh, e):
        return e if en else zh

    res = json.load(open(os.path.join(WORK, "results.json")))
    objs = res["objects"]
    names = sorted(objs)
    view_std = np.array([objs[n]["view_std"] for n in names])              # (O, 6)
    iou = np.array([[np.mean([objs[n]["reproj"][s][j]["mask_iou"] for s in objs[n]["reproj"]])
                     for j in range(6)] for n in names])
    swap = np.array([[objs[n]["swap"][j]["cd_to_seed0"] for j in range(6)] for n in names])
    base = np.array([objs[n]["cd_seed0_seed1"] for n in names])
    out = {"gpu": res["gpu"], "objects": names, "azimuths": AZIMUTHS,
           "view_std_mean": view_std.mean(0).tolist(), "mask_iou_mean": iou.mean(0).tolist(),
           "swap_cd_mean": swap.mean(0).tolist(), "cd_seed0_seed1_mean": float(base.mean()),
           "cd_4v_6v_mean": float(np.mean([objs[n]["cd_4v_6v"] for n in names]))}
    os.makedirs(OUT_ASSETS, exist_ok=True)
    if not en:
        with open(os.path.join(OUT_ASSETS, "mv_inconsistency.json"), "w") as f:
            json.dump(out, f, indent=1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    lab = [f"{a}°/{e}°" for a, e in zip(AZIMUTHS, ELEVATIONS)]
    axes[0].bar(lab, out["view_std_mean"], color="#2f5d8a")
    axes[0].set_title(tr("不同种子之间的像素标准差", "pixel std across seeds"))
    axes[1].bar(lab, out["mask_iou_mean"], color="#15803d")
    axes[1].set_title(tr("重建 mesh 和生成视角的 mask IoU", "mask IoU, mesh vs generated view"))
    axes[2].bar(lab, out["swap_cd_mean"], color="#c2410c")
    axes[2].axhline(out["cd_seed0_seed1_mean"], ls="--", color="#667085",
                    label=tr("两个种子的完整重建之间", "between two full reconstructions"))
    axes[2].set_title(tr("换掉一个视角后的 Chamfer 距离", "Chamfer distance after swapping a view"))
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel(tr("视角（方位角/仰角）", "view (azimuth/elevation)"))
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_ASSETS, "mv_inconsistency-en.png" if en else
                             "mv_inconsistency.png"), dpi=130)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gen", "recon", "summary"])
    p.add_argument("--inputs", default="examples")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--steps", type=int, default=75)
    p.add_argument("--max-images", type=int, default=8)
    p.add_argument("--config", default="configs/instant-mesh-large.yaml")
    a = p.parse_args()
    sys.path.insert(0, os.getcwd())
    {"gen": gen, "recon": recon, "summary": summary}[a.cmd](a)
