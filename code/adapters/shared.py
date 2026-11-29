"""三个实验（ControlNet / T2I-Adapter / LoRA）共用的工具。

- 数据：FashionMNIST，图像缩放到 [-1, 1]，和 DDPM 篇一致。
- 条件图：OpenCV Canny(50, 150) 边缘图，取值 {0, 1}。
- 底模：DDPM 篇的类别条件 Tiny U-Net（base_channels=48, T=300），由 train_base.py 训练。
- 采样：η = 0 的 DDIM（DDIM 篇第 6 节），"噪声预测网络"可以换成任意 eps_fn。
- 评估：生成图的 Canny 边缘和条件边缘图之间的 F1（允许 1 像素误差）。

符号：t 是 0-based 下标 0..T-1，x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps。
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]           # code/
sys.path.insert(0, str(CODE / "diffusion"))          # 复用 code/diffusion/src
from src.schedule import make_beta_schedule                    # noqa: E402
from src.sample import ddim_timesteps                          # noqa: E402
from src.time_embedding import sinusoidal_timestep_embedding   # noqa: E402,F401
from src.unet import ClassConditionedTinyUNet                  # noqa: E402

DATA = CODE / "data" / "FashionMNIST" / "raw"
OUT = Path(__file__).resolve().parent / "outputs"   # 结果都放这里，不进 git
OUT.mkdir(exist_ok=True)
BASE_CKPT = Path(os.environ.get("BASE_CKPT", OUT / "base_ddpm.pt"))   # 可用环境变量换成别的底模

T = 300                                              # 扩散步数，和 DDPM 篇一致
NUM_CLASSES = 10                                     # 类别 id 10 是"空类别" ∅（CFG 用）


def load_fmnist(split="train"):
    """读 FashionMNIST 原始文件，返回 x: [N, 1, 28, 28] in [-1, 1]，y: [N] long。

    数据不存在时先下载（见 README）。
    """
    pre = "train" if split == "train" else "t10k"
    with open(DATA / f"{pre}-images-idx3-ubyte", "rb") as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 1, 28, 28)
    with open(DATA / f"{pre}-labels-idx1-ubyte", "rb") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    x = torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0)      # [0, 255] -> [-1, 1]
    return x, torch.from_numpy(y.astype(np.int64))


def to_uint8(x):
    """[-1, 1] 的 tensor [N, 1, H, W] -> uint8 numpy [N, H, W]，给 OpenCV 用。"""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().squeeze(1).cpu().numpy()


def canny(x, low=50, high=150):
    """逐张提取 Canny 边缘：[-1, 1] 的 [N, 1, H, W] -> {0, 1} 的 float [N, 1, H, W]。"""
    edges = np.stack([cv2.Canny(img, low, high) for img in to_uint8(x)])   # 0 或 255
    return torch.from_numpy(edges > 0).float().unsqueeze(1)


def edge_f1(generated, cond_edges, tol=1):
    """生成图的边缘 vs 条件边缘图的平均 F1（允许 tol 像素误差）。

    precision = 生成边缘里落在条件边缘 tol 像素邻域内的比例
    recall    = 条件边缘里落在生成边缘 tol 像素邻域内的比例
    注意：不受控的生成图和随便一张不匹配的边缘图比，F1 也有约 0.64（衣服都在画面中间），
    所以要看比这个基线高多少，而不是绝对值。
    """
    gen = canny(generated).squeeze(1).numpy().astype(np.uint8)
    ref = cond_edges.squeeze(1).cpu().numpy().astype(np.uint8)
    kernel = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    scores = []
    for g, r in zip(gen, ref):
        g_dil, r_dil = cv2.dilate(g, kernel), cv2.dilate(r, kernel)
        p = (g & r_dil).sum() / max(g.sum(), 1)
        rc = (r & g_dil).sum() / max(r.sum(), 1)
        scores.append(0.0 if p + rc == 0 else 2 * p * rc / (p + rc))
    return float(np.mean(scores))


def make_base_unet():
    """DDPM 篇第 9 节的类别条件 Tiny U-Net（约 46 万参数）。"""
    return ClassConditionedTinyUNet(NUM_CLASSES, in_channels=1, base_channels=48, time_dim=128)


def load_base(frozen=True):
    """加载 train_base.py 训好的底模。frozen=True 时关掉梯度并切到 eval。"""
    if not BASE_CKPT.exists():
        raise FileNotFoundError(f"{BASE_CKPT} 不存在，先运行 python train_base.py（CPU 约 25 分钟）")
    model = make_base_unet()
    model.load_state_dict(torch.load(BASE_CKPT, map_location="cpu"))
    if frozen:
        model.requires_grad_(False).eval()
    return model


def schedule():
    return make_beta_schedule(T)


def q_sample(x0, t, sched):
    """前向加噪一步到位：x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps，返回 (x_t, eps)。"""
    noise = torch.randn_like(x0)
    a = sched["sqrt_alpha_bars"][t].view(-1, 1, 1, 1)      # [B] -> [B,1,1,1]，否则会和 W 维对齐
    s = sched["sqrt_one_minus_alpha_bars"][t].view(-1, 1, 1, 1)
    return a * x0 + s * noise, noise


def drop_labels(y, p):
    """以概率 p 把类别换成 ∅。训练时丢类别，逼着模型只看条件图也能生成（对应论文里置空 prompt）。"""
    return torch.where(torch.rand(y.shape) < p, torch.full_like(y, NUM_CLASSES), y)


@torch.no_grad()
def ddim_sample(eps_fn, x_T, sched, num_steps=20):
    """η = 0 的 DDIM。eps_fn(x_t, t) -> eps_hat，条件图 / 类别 / scale 都由调用方包进 eps_fn。

    x0_hat = (x_t - sqrt(1 - abar_t) eps) / sqrt(abar_t)
    x_s    = sqrt(abar_s) x0_hat + sqrt(1 - abar_s) eps          （s 是下一个选中的时间步）
    """
    steps = ddim_timesteps(T, num_steps)                   # 299, ..., 0（DDIM 篇 6 节）
    x = x_T.clone()
    for i, t_index in enumerate(steps):
        prev = steps[i + 1] if i + 1 < len(steps) else -1  # -1 表示跳到干净图
        t = torch.full((x.shape[0],), t_index, dtype=torch.long)
        eps = eps_fn(x, t)
        abar_t = sched["alpha_bars"][t_index]
        abar_s = sched["alpha_bars"][prev] if prev >= 0 else abar_t.new_tensor(1.0)
        x0_hat = (x - (1 - abar_t).sqrt() * eps) / abar_t.sqrt()
        x = abar_s.sqrt() * x0_hat + (1 - abar_s).sqrt() * eps
    return x


def eval_set(n=64, seed=123):
    """固定的评估集：测试集前 n 张图、它们的边缘图、固定的 x_T。

    x_T 和条件图都固定，不同训练步数之间的差异才不会被采样噪声淹没。
    """
    x, y = load_fmnist("test")
    x, y = x[:n], y[:n]
    g = torch.Generator().manual_seed(seed)
    x_T = torch.randn(n, 1, 28, 28, generator=g)
    return x, y, canny(x), x_T


def null_labels(n):
    """全部是空类别 ∅ 的标签，用于"不给类别"的生成。"""
    return torch.full((n,), NUM_CLASSES, dtype=torch.long)


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_grid(rows, path, labels=None):
    """把若干行图片（每行 [N, 1, 28, 28]，取值 [-1, 1] 或 {0, 1}）拼成一张 png。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = rows[0].shape[0]
    fig, axes = plt.subplots(len(rows), n, figsize=(n * 0.8, len(rows) * 0.85), squeeze=False)
    for r, imgs in enumerate(rows):
        imgs = imgs.detach().float()
        if imgs.min() >= 0:                       # {0,1} 的边缘图 -> [-1, 1]
            imgs = imgs * 2 - 1
        for c in range(n):
            ax = axes[r][c]
            ax.imshow(imgs[c, 0].clamp(-1, 1).numpy(), cmap="gray", vmin=-1, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
        if labels:
            axes[r][0].set_ylabel(labels[r], rotation=0, ha="right", va="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
