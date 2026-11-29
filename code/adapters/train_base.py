"""训练三个实验共用的底模：DDPM 篇的类别条件 Tiny U-Net（CPU 约 25 分钟）。

设置和 DDPM 篇第 6 节一致：FashionMNIST，T = 300，base_channels = 48，
batch 128，AdamW 学习率 1e-3，4000 步，10% 的样本把类别换成 ∅（CFG 训练）。
训练目标：L = || eps - eps_theta(x_t, t, y) ||^2，t ~ Uniform{0..T-1}。

用法：python train_base.py [steps]     结果：outputs/base_ddpm.pt
"""
import os
import sys
import time

import torch
import torch.nn.functional as F

from shared import BASE_CKPT, OUT, drop_labels, load_fmnist, make_base_unet, q_sample, schedule

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
BATCH, LR, P_DROP = 128, 1e-3, 0.1

torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("THREADS", 4)))

x_train, y_train = load_fmnist("train")
sched = schedule()
model = make_base_unet()
opt = torch.optim.AdamW(model.parameters(), lr=LR)
print(f"params: {sum(p.numel() for p in model.parameters()):,}")

t0, losses = time.time(), []
for step in range(1, STEPS + 1):
    idx = torch.randint(0, len(x_train), (BATCH,))
    x0, y = x_train[idx], drop_labels(y_train[idx], P_DROP)       # CFG：10% 丢类别
    t = torch.randint(0, sched["betas"].shape[0], (BATCH,))       # 每张图独立抽 t
    x_t, noise = q_sample(x0, t, sched)
    loss = F.mse_loss(model(x_t, t, y), noise)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    losses.append(loss.item())
    if step % 250 == 0:
        print(f"step {step:5d}  loss {sum(losses[-250:]) / 250:.4f}  {time.time() - t0:.0f}s", flush=True)

torch.save(model.state_dict(), BASE_CKPT)
torch.save(losses, OUT / "base_losses.pt")
print("saved", BASE_CKPT)
