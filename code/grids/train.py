"""Same scene, same renderer, about the same number of parameters: the NeRF MLP vs a dense voxel
grid vs a multiresolution hash grid vs triplanes, as test PSNR over training time.

Every setting uses one network, 256 stratified samples per ray in [NEAR, FAR] (as the NeRF post's
no_hier setting), points outside the scene box [-1, 1]^3 get zero density, white background.

    python ../nerf/scene.py --res 100 --n-train 100        # once (the NeRF post's scene)
    python train.py all --device cuda                       # or: mlp voxel hash triplane ...
    python train.py hash --steps 300 --device cpu           # a quick smoke run

Results: ../../assets/triplane/<config>.json; checkpoints with the test renders: ckpt/<config>.pt.
"""
import argparse
import json
import os
import time

import torch

from grids import DenseGrid, GridField, HashGrid, OccupancyGrid, Triplane, n_params
import nerf
from nerf import NeRF, evaluate, pixel_rays, psnr, stratified, volume_render

N_SAMPLES = 256
CONFIGS = {   # parameter counts are checked in grids_checks.py
    "mlp": dict(kind="mlp"),                                                        # 595,844
    "voxel": dict(kind="voxel", res=52, C=4),                                       # 562,432 + 8.5k
    "hash": dict(kind="hash", L=16, F=2, log2_T=14, n_min=16, n_max=256),           # 479,458 + 10k
    "triplane": dict(kind="triplane", res=128, C=12, fuse="sum"),                   # 589,824 + 9k
    "triplane_prod": dict(kind="triplane", res=128, C=12, fuse="prod"),
    "hash_occ": dict(kind="hash", L=16, F=2, log2_T=14, n_min=16, n_max=256, occ=True),
}


def build_field(cfg):
    k = cfg["kind"]
    if k == "mlp":
        return NeRF(L_x=10, L_d=4, depth=8, width=256, skip=5)
    if k == "voxel":
        enc = DenseGrid(cfg["res"], cfg["C"])
    elif k == "hash":
        enc = HashGrid(cfg["L"], cfg["F"], cfg["log2_T"], cfg["n_min"], cfg["n_max"])
    else:
        enc = Triplane(cfg["res"], cfg["C"], cfg["fuse"])
    return GridField(enc)


class Renderer(torch.nn.Module):
    """Stratified samples, query the field only where it can be non-zero, volume rendering."""

    def __init__(self, field, n=N_SAMPLES, occ=None):
        super().__init__()
        self.field, self.n, self.occ = field, n, occ

    def forward(self, o, d, perturb=True):
        t = stratified(len(o), self.n, perturb, o.device)
        x = o[:, None] + t[..., None] * d[:, None]                 # (R, N, 3)
        m = (x.abs() <= 1).all(-1)                                 # inside the scene box
        if self.occ is not None:
            m = m & self.occ(x)                                    # and in an occupied cell
        sigma, rgb = x.new_zeros(x.shape[:2]), x.new_zeros(x.shape)
        if m.any():
            s, c = self.field(x[m], d[:, None].expand_as(x)[m])
            sigma[m], rgb[m] = s, c
        return {"fine": volume_render(sigma, rgb, t), "n_queried": m.sum().item()}


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def train(name, steps=20000, batch=2048, device="cpu", seed=0, eval_every=500, tv=0.0):
    cfg = CONFIGS[name]
    torch.manual_seed(seed)
    data = torch.load("../nerf/data/scene.pt")
    K, W, H, tr = data["K"], data["W"], data["H"], data["train"]
    rays = [pixel_rays(K, c, W, H) for c in tr["poses"]]
    O = torch.stack([r[0] for r in rays]).reshape(-1, 3).float().to(device)
    D = torch.stack([r[1] for r in rays]).reshape(-1, 3).float().to(device)
    C = tr["images"].reshape(-1, 3).to(device)
    field = build_field(cfg).to(device)
    occ = None
    if cfg.get("occ"):
        delta = (nerf.FAR - nerf.NEAR) / N_SAMPLES
        occ = OccupancyGrid(res=64, thresh=0.01 / delta, device=device)   # opacity 0.01 per step
    model = Renderer(field, occ=occ)
    if cfg["kind"] == "mlp":                       # the NeRF post's optimizer
        lr, opt = 5e-4, torch.optim.Adam(field.parameters(), lr=5e-4)
    else:                                          # Instant-NGP's: high lr, beta2 0.99, tiny eps
        lr = 1e-2
        opt = torch.optim.Adam(field.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-15)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 ** (s / steps))
    curve, t_train, queried = [], 0.0, 0
    for step in range(1, steps + 1):
        sync(device); t0 = time.time()
        if occ is not None:
            occ.update(field, step)
        idx = torch.randint(len(O), (batch,), device=device)
        out = model(O[idx], D[idx])
        loss = ((out["fine"][0] - C[idx]) ** 2).mean()
        if tv > 0 and hasattr(field, "enc") and hasattr(field.enc, "tv"):
            loss = loss + tv * field.enc.tv()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        sync(device); t_train += time.time() - t0
        queried += out["n_queried"]
        if step % eval_every == 0 or step == 1:
            ps, _, _ = evaluate(model, data, views=[0, 1])
            curve.append([step, round(t_train, 2), round(psnr(out["fine"][0], C[idx]), 3),
                          round(sum(ps) / len(ps), 3)])
            print(f"{name} step {step} {t_train:.0f}s train {curve[-1][2]:.2f} "
                  f"test(2 views) {curve[-1][3]:.2f}", flush=True)
    ps, derr, renders = evaluate(model, data)
    os.makedirs("ckpt", exist_ok=True)
    torch.save({"model": field.cpu().state_dict(), "config": name, "renders": renders},
               f"ckpt/{name}.pt")
    res = {"config": name, "cfg": cfg, "params": n_params(field), "test_psnr": sum(ps) / len(ps),
           "test_psnr_each": ps, "depth_err": sum(derr) / len(derr),
           "curve_columns": ["step", "train_seconds", "train_psnr_batch", "test_psnr_2views"],
           "curve": curve, "train_seconds": round(t_train), "steps": steps, "batch": batch,
           "lr": lr, "tv": tv, "device": device,
           "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else "",
           "queried_per_ray": queried / (steps * batch), "samples_per_ray": N_SAMPLES}
    print(f"{name}: {res['params']:,} params, test PSNR {res['test_psnr']:.2f} dB, "
          f"depth err {res['depth_err']:.3f}, {res['train_seconds']} s, "
          f"{res['queried_per_ray']:.1f} of {N_SAMPLES} samples queried per ray")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+", help="names in CONFIGS, or 'all'")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--tv", type=float, default=0.0, help="total-variation weight (voxel, triplane)")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("../../assets/triplane", exist_ok=True)
    names = list(CONFIGS) if args.configs == ["all"] else args.configs
    for n in names:
        res = train(n, args.steps, args.batch, args.device, tv=args.tv)
        json.dump(res, open(f"../../assets/triplane/{n}.json", "w"), indent=1)
