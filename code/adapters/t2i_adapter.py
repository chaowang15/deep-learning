"""T2I-Adapter 篇第 6 节的完整实验：和 ControlNet 实验完全相同的设置，只把控制模块换成 T2I-Adapter（CPU 约 10 分钟）。

博客：https://chaowang15.github.io/deep-learning/t2i-adapter/

结构（第 3、6.1 节）：
    adapter 只看条件图 c，不看 x_t 和 t：F_c = [f0, f1] = Adapter(c)，整个采样只算一次。
    F_enc^i ← F_enc^i + ω · F_c^i，加在 Tiny U-Net 的两个分辨率上（28×28 和 14×14）。
    没有零初始化，所以第 0 步的输出已经被扰动（和 ControlNet 的关键区别）。

实验：
    冻结的 base、Canny 条件、batch 64、AdamW 1e-4、50% 丢类别、均匀采样 t，2000 步；
    评估：测试集前 64 张的边缘图，不给类别，DDIM 20 步，固定 x_T（seed 123），边缘 F1；
    另外测 ω 扫描和推理耗时（adapter 只算一次 vs 每步重算 vs ControlNet）。

用法：
    python t2i_adapter.py           # 训练 + 评估，结果 outputs/t2i_adapter.*
    python t2i_adapter.py --figs    # 画 F1 曲线（有 controlnet_zero.json 时一起画）和样本图
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared import (OUT, canny, count_trainable, ddim_sample, drop_labels, edge_f1, eval_set,
                    load_base, load_fmnist, null_labels, q_sample, save_grid, schedule,
                    sinusoidal_timestep_embedding)


# ---- 3.1 节的基本块：和 SD 上的 FullAdapter 用同一种 ResBlock ---------------------------------
class AdapterResnetBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.block2 = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return x + self.block2(F.relu(self.block1(x)))            # 没有归一化层，也不吃时间步


# ---- 5.1 节：两级的 Tiny T2I-Adapter ----------------------------------------------------------
class TinyT2IAdapter(nn.Module):
    """条件图 [B, 1, H, W] -> [f0: [B, c, H, W], f1: [B, 2c, H/2, W/2]]，对应 Tiny U-Net 的两个分辨率。
    图只有 28×28，不需要 SD 版本里的 PixelUnshuffle(8)。"""

    def __init__(self, cond_channels=1, base_channels=48):
        super().__init__()
        c = base_channels
        self.conv_in = nn.Conv2d(cond_channels, c, 3, padding=1)
        self.stage0 = nn.Sequential(AdapterResnetBlock(c), AdapterResnetBlock(c))
        self.down = nn.AvgPool2d(2)
        self.in_conv1 = nn.Conv2d(c, 2 * c, 1)
        self.stage1 = nn.Sequential(AdapterResnetBlock(2 * c), AdapterResnetBlock(2 * c))

    def forward(self, cond):
        f0 = self.stage0(self.conv_in(cond))                       # [B, c, H, W]
        f1 = self.stage1(self.in_conv1(self.down(f0)))             # [B, 2c, H/2, W/2]
        return [f0, f1]


def tiny_unet_forward_with_adapter(unet, x_t, t, labels, feats, scale=1.0):
    """冻结的 ClassConditionedTinyUNet；在两个分辨率上把 adapter 特征加到编码器特征上。"""
    emb = unet.time_mlp(sinusoidal_timestep_embedding(t, unet.time_dim))
    emb = emb + unet.class_embedding(labels)
    skip = unet.encoder(x_t, emb) + scale * feats[0]               # 第 1 级：既进 skip，也往下传
    h = unet.bottleneck(unet.down(skip), emb) + scale * feats[1]   # 第 2 级
    h = unet.attention(h)
    h = torch.cat([unet.up(h), skip], dim=1)
    return unet.output(unet.decoder(h, emb))


@torch.no_grad()
def generate(base, adapter, cond, x_T, sched, scale=1.0):
    """adapter 特征在采样循环外面算一次（它不依赖 x_t 和 t），每步复用。"""
    adapter.eval()
    feats = adapter(cond)
    y = null_labels(cond.shape[0])
    return ddim_sample(lambda x, t: tiny_unet_forward_with_adapter(base, x, t, y, feats, scale), x_T, sched)


def timing(base, adapter, cond, x_T, sched, repeats=3):
    """64 张、DDIM 20 步的耗时（取 3 次最小值）：只跑 base / adapter 算一次 / adapter 每步重算。"""
    y = null_labels(cond.shape[0])

    def best(fn):
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return round(min(ts), 3)

    with torch.no_grad():
        return {
            "base_only": best(lambda: ddim_sample(lambda x, t: base(x, t, y), x_T, sched)),
            "adapter_once": best(lambda: generate(base, adapter, cond, x_T, sched)),
            # 错误但常见的写法：每一步都重新算 adapter，抹掉了它"只算一次"的优点
            "adapter_every_step": best(lambda: ddim_sample(
                lambda x, t: tiny_unet_forward_with_adapter(base, x, t, y, adapter(cond)), x_T, sched)),
        }


def train(args):
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    sched = schedule()
    x_train, y_train = load_fmnist("train")
    edges_train = canny(x_train)
    x_ev, _, e_ev, xT_ev = eval_set()

    base = load_base()                                          # 冻结、eval
    adapter = TinyT2IAdapter()
    print(f"adapter params: {count_trainable(adapter):,}")      # 页面：236,160
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-4)

    # 自检：ω = 0 精确退回 base
    with torch.no_grad():
        x, t, y = torch.randn(4, 1, 28, 28), torch.randint(0, 300, (4,)), null_labels(4)
        feats = adapter(e_ev[:4])
        assert torch.equal(tiny_unet_forward_with_adapter(base, x, t, y, feats, 0.0), base(x, t, y))

    log, snapshots, t0 = {"steps": [], "f1": []}, {}, time.time()

    def evaluate(step):
        imgs = generate(base, adapter, e_ev, xT_ev, sched)
        log["steps"].append(step), log["f1"].append(edge_f1(imgs, e_ev))
        if step in args.snap:
            snapshots[step] = imgs[:8]
        print(f"step {step:5d}  F1 {log['f1'][-1]:.3f}  {time.time() - t0:.0f}s", flush=True)

    evaluate(0)
    for step in range(1, args.steps + 1):
        adapter.train()
        idx = torch.randint(0, len(x_train), (64,))
        x0, cond = x_train[idx], edges_train[idx]
        y = drop_labels(y_train[idx], 0.5)                       # 50% 丢类别，和 ControlNet 实验一致
        t = torch.randint(0, sched["betas"].shape[0], (64,))     # 均匀 t（SD 上论文用三次方采样，4.2 节）
        x_t, noise = q_sample(x0, t, sched)
        pred = tiny_unet_forward_with_adapter(base, x_t, t, y, adapter(cond))
        loss = F.mse_loss(pred, noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()                                          # 梯度穿过冻结的 base 回到 adapter
        opt.step()
        if step % args.eval_every == 0:
            evaluate(step)

    log["omega_sweep"] = {str(w): edge_f1(generate(base, adapter, e_ev, xT_ev, sched, w), e_ev)
                          for w in [0, 0.5, 1.0, 1.5, 2.0]}
    log["timing_s"] = timing(base, adapter, e_ev, xT_ev, sched)
    torch.save(adapter.state_dict(), OUT / "t2i_adapter.pt")
    torch.save({"snapshots": snapshots, "cond": e_ev[:8], "real": x_ev[:8]}, OUT / "t2i_adapter_snaps.pt")
    (OUT / "t2i_adapter.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k not in ("steps", "f1")}, indent=1))


def figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    log = json.loads((OUT / "t2i_adapter.json").read_text())
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(log["steps"], log["f1"], label="T2I-Adapter")
    cn = OUT / "controlnet_zero.json"
    if cn.exists():                                              # 同一套设置下的 ControlNet，可直接比
        c = json.loads(cn.read_text())
        ax.plot(c["steps"], c["f1"], "--", label="ControlNet (zero init)")
        ax.axhline(c["baseline_mismatched"], ls=":", c="gray")
    ax.set_xlabel("training step"), ax.set_ylabel("edge F1"), ax.legend()
    fig.tight_layout(), fig.savefig(OUT / "t2i_f1_vs_controlnet.png", dpi=120)

    snaps = torch.load(OUT / "t2i_adapter_snaps.pt")
    keys = sorted(snaps["snapshots"])
    rows = [snaps["cond"]] + [snaps["snapshots"][k] for k in keys] + [snaps["real"]]
    save_grid(rows, OUT / "t2i_samples.png", ["edges"] + [f"step {k}" for k in keys] + ["real"])
    print("figures written to", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--snap", type=int, nargs="*", default=[0, 200, 500, 1000, 2000])
    ap.add_argument("--figs", action="store_true")
    a = ap.parse_args()
    figs() if a.figs else train(a)
