"""ControlNet 篇第 4、5 节的完整实验：在冻结的 Tiny U-Net 上训练一个 Canny ControlNet（CPU 约 12 分钟）。

博客：https://chaowang15.github.io/deep-learning/controlnet/

结构（第 4 节）：
    控制分支 = 复制 base 的前半段（time_mlp、class_embedding、encoder、down、bottleneck）
             + 条件编码器 + 三个零卷积。
    h_skip ← h_skip + s · Z(F_copy(x_t + Z(E(c))))_skip
    h_mid  ← h_mid  + s · Z(F_copy(x_t + Z(E(c))))_mid
    零卷积的 weight、bias 都是 0，所以第 0 步的输出和 base 逐位相同。

实验（第 5 节）：
    batch 64，AdamW 1e-4，3000 步，50% 丢类别（对应论文 50% 置空 prompt）；
    评估：测试集前 64 张的边缘图作条件，不给类别，DDIM 20 步，固定 x_T（seed 123），算边缘 F1。

用法：
    python controlnet.py                       # 零初始化，3000 步，结果 outputs/controlnet_zero.*
    python controlnet.py --init random --steps 1500   # 第 5.2 节：输出零卷积换成随机初始化
    python controlnet.py --figs                # 读两次运行的结果，画 4.1–4.3 的图
"""
import argparse
import copy
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared import (OUT, canny, count_trainable, ddim_sample, drop_labels, edge_f1, eval_set,
                    load_base, load_fmnist, null_labels, q_sample, save_grid, schedule,
                    sinusoidal_timestep_embedding)


# ---- 3.1 零卷积 ----------------------------------------------------------------------------
def make_zero_conv(in_channels, out_channels=None, kernel_size=1):
    """weight 和 bias 都为 0 的卷积：[B, C_in, H, W] -> [B, C_out, H, W]，初始输出恒为 0。"""
    layer = nn.Conv2d(in_channels, out_channels or in_channels, kernel_size, padding=kernel_size // 2)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


# ---- 3.2 控制分支 --------------------------------------------------------------------------
class TinyControlBranch(nn.Module):
    """和页面 3.2 节相同，只多复制了一份 class_embedding：base 是类别条件模型，
    拷贝要和 base 用同样的条件向量 cond = time_emb + class_emb(y)。"""

    def __init__(self, base_unet, condition_channels=1, hint_channels=16, zero_init=True):
        super().__init__()
        c = base_unet.encoder.conv1.out_channels        # 基础通道数（48）
        in_ch = base_unet.encoder.conv1.in_channels     # x_t 的通道数（1）
        self.time_dim = base_unet.time_dim
        # Θ_c：复制原 U-Net 的前半段（数值相同、参数独立）
        self.time_mlp = copy.deepcopy(base_unet.time_mlp)
        self.class_embedding = copy.deepcopy(base_unet.class_embedding)
        self.encoder = copy.deepcopy(base_unet.encoder)
        self.down = copy.deepcopy(base_unet.down)
        self.bottleneck = copy.deepcopy(base_unet.bottleneck)
        # 条件编码器 E：普通卷积，正常初始化
        self.cond_encoder = nn.Sequential(
            nn.Conv2d(condition_channels, hint_channels, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hint_channels, hint_channels, 3, padding=1), nn.SiLU(),
        )
        self.cond_zero = make_zero_conv(hint_channels, in_ch)     # Θ_z1：条件 -> x_t 的通道数
        if zero_init:                                             # Θ_z2：两个输出各一个
            self.skip_zero, self.mid_zero = make_zero_conv(c), make_zero_conv(2 * c)
        else:                                                     # 4.2 节的对照：普通随机初始化
            self.skip_zero, self.mid_zero = nn.Conv2d(c, c, 1), nn.Conv2d(2 * c, 2 * c, 1)

    def forward(self, x_t, t, labels, cond):         # cond: [B, 1, H, W]，和 x_t 同分辨率
        emb = self.time_mlp(sinusoidal_timestep_embedding(t, self.time_dim)) + self.class_embedding(labels)
        h = x_t + self.cond_zero(self.cond_encoder(cond))         # x + Z(E(c))
        skip = self.encoder(h, emb)                               # [B, c, H, W]
        mid = self.bottleneck(self.down(skip), emb)               # [B, 2c, H/2, W/2]
        return self.skip_zero(skip), self.mid_zero(mid)           # 两个残差，零初始化时都是 0


# ---- 3.3 和冻结的 U-Net 合起来 --------------------------------------------------------------
class TinyControlNet(nn.Module):
    def __init__(self, base_unet, zero_init=True):
        super().__init__()
        # 顺序很重要：先复制，再冻结。deepcopy 会把 requires_grad 一起复制，
        # 先冻结再复制，拷贝也是冻结的，而且不会报错（页面易错点 1）。
        self.control = TinyControlBranch(base_unet, zero_init=zero_init)
        self.base = base_unet.requires_grad_(False).eval()

    def train(self, mode=True):                      # 训练模式只作用于控制分支，base 始终 eval
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, x_t, t, labels, cond, control_scale=1.0):
        r_skip, r_mid = self.control(x_t, t, labels, cond)          # 可训练分支：两个残差
        b = self.base
        # 注意：冻结 ≠ no_grad。残差要经过冻结的 decoder 才影响 loss，梯度必须穿过去。
        emb = b.time_mlp(sinusoidal_timestep_embedding(t, b.time_dim)) + b.class_embedding(labels)
        skip = b.encoder(x_t, emb)                                   # [B, c, H, W]
        h = b.attention(b.bottleneck(b.down(skip), emb))             # [B, 2c, H/2, W/2]
        h = h + control_scale * r_mid                                # h̃_mid = h_mid + s·r_mid
        skip = skip + control_scale * r_skip                         # h̃_skip = h_skip + s·r_skip
        h = torch.cat([b.up(h), skip], dim=1)
        return b.output(b.decoder(h, emb))                           # eps_hat，[B, 1, H, W]


def self_check(model, base):
    """页面 3.4 节的三个检查：初始输出等于 base；先复制后冻结；第一次反向只有输出零卷积有梯度。"""
    x_t, t = torch.randn(4, 1, 28, 28), torch.randint(0, 300, (4,))
    y, cond = null_labels(4), (torch.rand(4, 1, 28, 28) > 0.8).float()
    with torch.no_grad():
        assert torch.equal(model(x_t, t, y, cond), base(x_t, t, y))
    assert all(not p.requires_grad for p in model.base.parameters())
    assert all(p.requires_grad for p in model.control.parameters())
    F.mse_loss(model(x_t, t, y, cond), torch.randn_like(x_t)).backward()
    grad = {n: p.grad.abs().sum().item() for n, p in model.control.named_parameters()}
    assert grad["skip_zero.weight"] > 0 and grad["mid_zero.weight"] > 0
    assert grad["encoder.conv1.weight"] == 0 and grad["cond_zero.weight"] == 0
    model.zero_grad(set_to_none=True)
    print("self-check passed")


@torch.no_grad()
def generate(model, cond, x_T, sched, scale=1.0):
    """不给类别（全 ∅），只靠边缘图控制。"""
    model.eval()
    y = null_labels(cond.shape[0])
    return ddim_sample(lambda x, t: model(x, t, y, cond, scale), x_T, sched)


def train(args):
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    sched = schedule()
    x_train, y_train = load_fmnist("train")
    edges_train = canny(x_train)                    # 一次性提取所有训练图的边缘（几秒）
    x_ev, _, e_ev, xT_ev = eval_set()

    # 这里必须拿"没冻结"的 base：TinyControlNet 内部先 deepcopy 再冻结。
    # 如果传进去的 base 已经冻结，复制出来的 encoder 等也是冻结的（页面易错点 1，self_check 会报错）。
    base = load_base(frozen=False)
    model = TinyControlNet(base, zero_init=args.init == "zero")
    if args.init == "zero":
        self_check(model, base)
    print(f"trainable params: {count_trainable(model):,}")        # 页面：328,433
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    # 不受控基线：base 不给类别的生成图，和"错开一位"的边缘图比
    base_imgs = ddim_sample(lambda x, t: base(x, t, null_labels(len(x))), xT_ev, sched)
    log = {"baseline_mismatched": edge_f1(base_imgs, e_ev.roll(1, 0)), "steps": [], "f1": []}
    snapshots = {}

    def evaluate(step):
        imgs = generate(model, e_ev, xT_ev, sched)
        log["steps"].append(step), log["f1"].append(edge_f1(imgs, e_ev))
        if step in args.snap:
            snapshots[step] = imgs[:8]
        print(f"step {step:5d}  F1 {log['f1'][-1]:.3f}  {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    evaluate(0)
    for step in range(1, args.steps + 1):
        model.train()
        idx = torch.randint(0, len(x_train), (64,))
        x0, cond = x_train[idx], edges_train[idx]
        y = drop_labels(y_train[idx], 0.5)                          # 50% 丢类别
        t = torch.randint(0, sched["betas"].shape[0], (64,))
        x_t, noise = q_sample(x0, t, sched)
        loss = F.mse_loss(model(x_t, t, y, cond), noise)            # ‖ε − ε_θ(x_t, t, y, c)‖²
        opt.zero_grad(set_to_none=True)
        loss.backward()                                             # 梯度穿过冻结的 decoder 回到残差
        opt.step()
        if step % args.eval_every == 0:
            evaluate(step)

    tag = f"controlnet_{args.init}"
    if args.init == "zero":                                         # 4.3 节：control scale 扫描（前 8 张）
        log["scale_sweep"] = {}
        sweep_imgs = []
        for s in [0, 0.25, 0.5, 1.0, 1.5, 2.0]:
            imgs = generate(model, e_ev[:8], xT_ev[:8], sched, scale=s)
            log["scale_sweep"][str(s)] = edge_f1(imgs, e_ev[:8])
            sweep_imgs.append(imgs)
        torch.save({"sweep": sweep_imgs}, OUT / f"{tag}_sweep.pt")
    torch.save(model.control.state_dict(), OUT / f"{tag}.pt")
    torch.save({"snapshots": snapshots, "cond": e_ev[:8], "real": x_ev[:8]}, OUT / f"{tag}_snaps.pt")
    (OUT / f"{tag}.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k not in ("steps", "f1")}, indent=1))


def figs():
    """画页面上的三类图（写到 outputs/，不覆盖博客的 assets/）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    snaps = torch.load(OUT / "controlnet_zero_snaps.pt")
    rows = [snaps["cond"]] + [snaps["snapshots"][k] for k in sorted(snaps["snapshots"])] + [snaps["real"]]
    names = ["edges"] + [f"step {k}" for k in sorted(snaps["snapshots"])] + ["real"]
    save_grid(rows, OUT / "controlnet_samples_over_steps.png", names)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for init in ["zero", "random"]:
        p = OUT / f"controlnet_{init}.json"
        if p.exists():
            log = json.loads(p.read_text())
            ax.plot(log["steps"], log["f1"], label=f"{init} init")
            ax.axhline(log["baseline_mismatched"], ls="--", c="gray")
    ax.set_xlabel("training step"), ax.set_ylabel("edge F1"), ax.legend()
    fig.tight_layout(), fig.savefig(OUT / "controlnet_f1_curve.png", dpi=120)

    sweep = torch.load(OUT / "controlnet_zero_sweep.pt")["sweep"]
    save_grid([snaps["cond"]] + sweep, OUT / "controlnet_scale_sweep.png",
              ["edges"] + [f"s={s}" for s in [0, 0.25, 0.5, 1.0, 1.5, 2.0]])
    print("figures written to", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", choices=["zero", "random"], default="zero")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--snap", type=int, nargs="*", default=[0, 200, 400, 600, 1000, 2000, 3000])
    ap.add_argument("--figs", action="store_true")
    a = ap.parse_args()
    figs() if a.figs else train(a)
