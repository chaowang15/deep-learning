"""Latent Diffusion 篇第 3–7 节的完整实验：FashionMNIST 上的两阶段 Tiny LDM，以及像素空间对照组。

博客：https://chaowang15.github.io/deep-learning/latent-diffusion/

两阶段（第 2.2 节）：
    第一阶段  自编码器  x [1,32,32] -> E -> z [4, 32/f, 32/f] -> D -> x̃，损失 ‖x − x̃‖₁ + 1e-6·KL
    第二阶段  冻结自编码器，在 z0 = s·E(x) 上训练 DDPM：‖ε − ε_θ(z_t, t, y)‖²，s = 1 / std(z)
    生成      z_T ~ N(0, I) -> DDIM + CFG 去噪 -> D(z0 / s)，解码只做一次

数据：FashionMNIST 补边到 32×32（填 −1，即黑色背景），范围 [-1, 1]。
    28 下采样两次是 7，再进 U-Net 的下采样就不整除了，所以先补到 32（页面实验易错点 1）。

用法（4 核 CPU）：
    python ldm.py ae 4            # 第一阶段，f = 4，2000 步
    python ldm.py ae 2            # 第 4 节的 f 对比（可选）
    python ldm.py ae 8            #                    （可选）
    python ldm.py latent          # 第二阶段：latent 空间扩散，3000 步
    python ldm.py pixel           # 对照组：同一个 U-Net 直接在像素上训练 3000 步（最慢）
    python ldm.py figs            # 画 7.1–7.3 和第 4 节的图
每一步都可以在命令行末尾加步数，例如 `python ldm.py pixel 1000`。结果都写到 outputs/，不进 git。
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "diffusion"))
from src.diffusion import drop_labels_for_cfg      # noqa: E402
from src.sample import ddim_timesteps, predict_noise  # noqa: E402
from src.schedule import make_beta_schedule         # noqa: E402
from src.unet import ClassConditionedTinyUNet       # noqa: E402

DATA = CODE / "data" / "FashionMNIST" / "raw"
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
T, NUM_CLASSES, BATCH = 300, 10, 64
torch.set_num_threads(int(os.environ.get("THREADS", 4)))


def load_fmnist32(split="train"):
    """x: [N, 1, 32, 32] in [-1, 1]（四周各补 2 像素的 −1），y: [N] long。"""
    pre = "train" if split == "train" else "t10k"
    with open(DATA / f"{pre}-images-idx3-ubyte", "rb") as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 1, 28, 28)
    with open(DATA / f"{pre}-labels-idx1-ubyte", "rb") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    x = torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0)
    return F.pad(x, (2, 2, 2, 2), value=-1.0), torch.from_numpy(y.astype(np.int64))


# ---- 3.3 一个最小的 KL 自编码器（和页面代码相同） ---------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return x + self.block(x)


class TinyEncoder(nn.Module):
    """x [B, C, H, W] -> (μ, log σ²)，各 [B, z_ch, H/f, W/f]，f = 2 ** num_down"""

    def __init__(self, in_ch=1, ch=64, z_ch=4, num_down=2):
        super().__init__()
        layers = [nn.Conv2d(in_ch, ch, 3, padding=1), ResBlock(ch)]
        for _ in range(num_down):
            layers += [nn.Conv2d(ch, ch, 3, stride=2, padding=1), ResBlock(ch)]   # 分辨率减半
        layers += [nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 2 * z_ch, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        mean, logvar = self.net(x).chunk(2, dim=1)        # 前一半通道是 μ，后一半是 log σ²
        return mean, logvar.clamp(-30.0, 20.0)


class TinyDecoder(nn.Module):
    """z [B, z_ch, h, w] -> x̃ [B, C, h·f, w·f]"""

    def __init__(self, out_ch=1, ch=64, z_ch=4, num_down=2):
        super().__init__()
        layers = [nn.Conv2d(z_ch, ch, 3, padding=1), ResBlock(ch)]
        for _ in range(num_down):
            layers += [nn.Upsample(scale_factor=2, mode="nearest"),
                       nn.Conv2d(ch, ch, 3, padding=1), ResBlock(ch)]   # 分辨率加倍
        layers += [nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, out_ch, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class TinyAutoencoderKL(nn.Module):
    def __init__(self, in_ch=1, ch=64, z_ch=4, num_down=2):
        super().__init__()
        self.encoder = TinyEncoder(in_ch, ch, z_ch, num_down)
        self.decoder = TinyDecoder(in_ch, ch, z_ch, num_down)

    def encode(self, x, sample=True):
        mean, logvar = self.encoder(x)
        if not sample:
            return mean, mean, logvar                     # 用均值（众数），结果确定
        z = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)   # z = μ + σ·ξ
        return z, mean, logvar

    def decode(self, z):
        return self.decoder(z)


def autoencoder_loss(model, x, kl_weight=1e-6):
    z, mean, logvar = model.encode(x)
    x_hat = model.decode(z)
    rec = (x - x_hat).abs().mean()                                        # ‖x − x̃‖₁
    kl = 0.5 * (mean.pow(2) + logvar.exp() - 1.0 - logvar).sum(dim=(1, 2, 3)).mean()
    return rec + kl_weight * kl, rec, kl


def psnr(x, x_hat):
    """图像在 [-1, 1]，换到 [0, 1] 再算：PSNR = 10 log10(1 / MSE)，对每张图算后取平均。"""
    mse = (((x - x_hat) / 2) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return (10 * torch.log10(1 / mse)).mean().item()


def ae_path(f):
    return OUT / f"ae_f{f}.pt"


def load_ae(f):
    ae = TinyAutoencoderKL(num_down=int(np.log2(f)))
    ae.load_state_dict(torch.load(ae_path(f)))
    return ae.requires_grad_(False).eval()


# ---- 第一阶段 ---------------------------------------------------------------------------
def train_ae(f=4, steps=2000):
    torch.manual_seed(0)
    x_train, _ = load_fmnist32("train")
    x_test, _ = load_fmnist32("test")
    ae = TinyAutoencoderKL(num_down=int(np.log2(f)))
    opt = torch.optim.Adam(ae.parameters(), lr=2e-4)
    t0 = time.time()
    for step in range(1, steps + 1):
        x = x_train[torch.randint(0, len(x_train), (BATCH,))]
        loss, rec, kl = autoencoder_loss(ae, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 250 == 0:
            print(f"[ae f={f}] step {step:5d}  L1 {rec.item():.4f}  KL {kl.item():.0f}  {time.time() - t0:.0f}s",
                  flush=True)
    ae.eval()
    with torch.no_grad():
        x = x_test[:2000]
        x_hat = ae.decode(ae.encode(x, sample=False)[0])          # 用均值重建
        mean = torch.cat([ae.encode(x_train[i:i + 2000], sample=False)[1] for i in range(0, 10000, 2000)])
    res = {"f": f, "latent_shape": list(mean.shape[1:]), "test_psnr_db": round(psnr(x, x_hat), 2),
           "latent_std": round(mean.std().item(), 3), "scale": round(1 / mean.std().item(), 3),
           "train_minutes": round((time.time() - t0) / 60, 1)}
    torch.save(ae.state_dict(), ae_path(f))
    (OUT / f"ae_f{f}.json").write_text(json.dumps(res, indent=1))
    print(res)


# ---- 第二阶段：latent 扩散；对照组：像素扩散 --------------------------------------------------
@torch.no_grad()
def cache_latents(ae, x, chunk=2000):
    """事先把全部训练图的 (μ, log σ²) 算好（页面实验易错点 2）：训练时只做一次重参数化采样，
    不用每步都过一次编码器，否则 latent 版的速度优势会被吃掉一大块。"""
    mus, logvars = [], []
    for i in range(0, len(x), chunk):
        _, m, lv = ae.encode(x[i:i + chunk], sample=False)
        mus.append(m), logvars.append(lv)
    return torch.cat(mus), torch.cat(logvars)


def train_diffusion(space, steps=3000):
    """space = "latent"：在 s·z 上训练（4×8×8）；space = "pixel"：同一个 U-Net 直接在 1×32×32 上训练。
    两边的 U-Net、超参数、步数、采样设置完全相同，只换输入空间（页面实验易错点 3）。"""
    torch.manual_seed(0)
    sched = make_beta_schedule(T)
    x_train, y_train = load_fmnist32("train")
    if space == "latent":
        ae = load_ae(4)
        mu, logvar = cache_latents(ae, x_train)
        scale = 1.0 / mu.std().item()                     # s = 1/σ̂（5.2 节）
        in_ch = mu.shape[1]
    else:
        scale, in_ch = 1.0, 1
    unet = ClassConditionedTinyUNet(NUM_CLASSES, in_channels=in_ch, base_channels=64, time_dim=128)
    opt = torch.optim.AdamW(unet.parameters(), lr=2e-4)
    print(f"[{space}] U-Net params {sum(p.numel() for p in unet.parameters()):,}  scale {scale:.3f}")

    losses, t0 = [], time.time()
    for step in range(1, steps + 1):
        unet.train()
        idx = torch.randint(0, len(x_train), (BATCH,))
        if space == "latent":
            z = mu[idx] + torch.exp(0.5 * logvar[idx]) * torch.randn_like(mu[idx])   # 从 q(z|x) 采样
            x0 = z * scale                                                          # z0 = s·E(x)
        else:
            x0 = x_train[idx]
        t = torch.randint(0, T, (BATCH,))
        noise = torch.randn_like(x0)
        a = sched["sqrt_alpha_bars"][t].view(-1, 1, 1, 1)
        b = sched["sqrt_one_minus_alpha_bars"][t].view(-1, 1, 1, 1)
        labels = drop_labels_for_cfg(y_train[idx], unet.null_class_id)             # 10% 丢标签
        loss = F.mse_loss(unet(a * x0 + b * noise, t, labels), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % 250 == 0:
            print(f"[{space}] step {step:5d}  loss {np.mean(losses[-250:]):.4f}  {time.time() - t0:.0f}s",
                  flush=True)
    train_s = time.time() - t0

    # 采样：每类 8 张，DDIM 50 步，CFG w = 3，固定初始噪声（seed 1）
    labels = torch.arange(NUM_CLASSES).repeat_interleave(8)
    shape = (in_ch, 8, 8) if space == "latent" else (1, 32, 32)
    x_T = torch.randn(len(labels), *shape, generator=torch.Generator().manual_seed(1))
    t1 = time.time()
    z0 = ddim_cfg(unet, x_T, labels, sched)
    sample_s = time.time() - t1
    t1 = time.time()
    with torch.no_grad():
        imgs = ae.decode(z0 / scale) if space == "latent" else z0         # 解码前除回 s
    decode_s = time.time() - t1

    res = {"space": space, "steps": steps, "sec_per_step": round(train_s / steps, 4),
           "train_minutes": round(train_s / 60, 1), "final_loss": round(float(np.mean(losses[-250:])), 4),
           "sample_80_s": round(sample_s, 2), "decode_80_s": round(decode_s, 2), "scale": round(scale, 3)}
    torch.save(unet.state_dict(), OUT / f"unet_{space}.pt")
    torch.save(imgs, OUT / f"samples_{space}.pt")
    (OUT / f"diffusion_{space}.json").write_text(json.dumps(res, indent=1))
    print(res)


@torch.no_grad()
def ddim_cfg(unet, x_T, labels, sched, num_steps=50, w=3.0):
    """η = 0 的 DDIM + CFG（5.4 节）。latent 和像素两边共用，只是 x 的形状不同。"""
    unet.eval()
    steps = ddim_timesteps(T, num_steps)
    x = x_T.clone()
    for i, t_index in enumerate(steps):
        prev = steps[i + 1] if i + 1 < len(steps) else -1
        t = torch.full((x.shape[0],), t_index, dtype=torch.long)
        eps = predict_noise(unet, x, t, labels, w)        # ε_u + w(ε_c − ε_u)
        abar_t = sched["alpha_bars"][t_index]
        abar_s = sched["alpha_bars"][prev] if prev >= 0 else abar_t.new_tensor(1.0)
        x0_hat = (x - (1 - abar_t).sqrt() * eps) / abar_t.sqrt()
        x = abar_s.sqrt() * x0_hat + (1 - abar_s).sqrt() * eps
    return x


# ---- 画图（写到 outputs/，不覆盖博客 assets/） ------------------------------------------------
def figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def grid(imgs, nrow):
        imgs = imgs.clamp(-1, 1)[:, 0]
        n, h, w = imgs.shape
        return imgs.view(n // nrow, nrow, h, w).permute(0, 2, 1, 3).reshape(n // nrow * h, nrow * w).numpy()

    x_test, _ = load_fmnist32("test")
    # 第 4 节：不同 f 的重建
    fs = [f for f in (2, 4, 8) if ae_path(f).exists()]
    rows = [x_test[:8]]
    with torch.no_grad():
        for f in fs:
            ae = load_ae(f)
            rows.append(ae.decode(ae.encode(x_test[:8], sample=False)[0]))
    plt.imsave(OUT / "recon_by_f.png", grid(torch.cat(rows), 8), cmap="gray", vmin=-1, vmax=1)

    # 7.1：latent 的 4 个通道（f = 4）
    ae = load_ae(4)
    with torch.no_grad():
        mean = ae.encode(x_test[:4], sample=False)[1]
    fig, axes = plt.subplots(4, 5, figsize=(6, 5))
    for r in range(4):
        axes[r][0].imshow(x_test[r, 0], cmap="gray")
        lim = mean[r].abs().max().item()
        for c in range(4):
            axes[r][c + 1].imshow(mean[r, c], cmap="bwr", vmin=-lim, vmax=lim)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout(), fig.savefig(OUT / "latent_channels.png", dpi=120)

    # 7.2：像素 vs latent 的生成结果（每行一类）
    for space in ("pixel", "latent"):
        p = OUT / f"samples_{space}.pt"
        if p.exists():
            plt.imsave(OUT / f"samples_{space}.png", grid(torch.load(p), 8), cmap="gray", vmin=-1, vmax=1)

    # 7.3：直接解码 N(0, I) vs 解码扩散生成的 latent
    scale = json.loads((OUT / "diffusion_latent.json").read_text())["scale"]
    with torch.no_grad():
        noise_dec = ae.decode(torch.randn(8, 4, 8, 8, generator=torch.Generator().manual_seed(0)) / scale)
    lat = torch.load(OUT / "samples_latent.pt")[::10][:8]
    plt.imsave(OUT / "decode_noise_vs_sample.png", grid(torch.cat([noise_dec, lat]), 8),
               cmap="gray", vmin=-1, vmax=1)
    print("figures written to", OUT)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "ae":
        train_ae(int(sys.argv[2]) if len(sys.argv) > 2 else 4, int(sys.argv[3]) if len(sys.argv) > 3 else 2000)
    elif cmd in ("latent", "pixel"):
        train_diffusion(cmd, int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
    elif cmd == "figs":
        figs()
    else:
        print(__doc__)
