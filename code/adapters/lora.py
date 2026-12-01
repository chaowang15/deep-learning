"""LoRA 篇第 4、5 节的完整实验：给冻结的 Tiny U-Net 训练一个"线稿风格" LoRA，并和全量微调比较（CPU 每组 3–4 分钟）。

博客：https://chaowang15.github.io/deep-learning/lora/

公式（第 3 节）：
    h = W0 x + s · (α/r) · B A x，W0 冻结；A: [r, k] 随机初始化，B: [d, r] 初始为 0，所以初始 ΔW = 0。
    卷积层（LoCon）：A 是 r 个输出通道的 k×k 卷积，B 是 1×1 卷积。
    合并：W ← W0 + s · (α/r) · B A，合并后推理零额外开销。

实验（第 5 节）：
    底模：DDPM 篇的类别条件 Tiny U-Net；新风格：训练图的 Canny 线稿（×2−1 到 [-1, 1]），类别不变。
    四组：全量微调（AdamW 1e-4）、LoRA r = 1 / 4 / 16（所有 Conv2d + Linear，α = r，AdamW 1e-3）。
    每组 1000 步，batch 64，10% 丢类别；验证：512 张测试线稿，固定的 t 和噪声，算去噪损失。
    采样：DDIM 50 步，CFG w = 3，每类一张，四组用同一个初始噪声。

用法：
    python lora.py              # 四组都跑，结果 outputs/lora.json 和 outputs/lora_*.pt
    python lora.py --only r4    # 只跑一组（full / r1 / r4 / r16）
    python lora.py --figs       # 画强度扫描、四组对比、验证曲线
"""
import argparse
import copy
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared import (NUM_CLASSES, OUT, canny, count_trainable, ddim_sample, drop_labels, load_base,
                    load_fmnist, q_sample, save_grid, schedule)
from src.sample import predict_noise


# ---- 3.1 线性层 --------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """y = W0 x + s · (α/r) · B A x；W0 冻结，只训练 A、B。"""

    def __init__(self, base: nn.Linear, r=4, alpha=4.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))       # A: [r, k]
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))      # B: [d, r]，初始为 0
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / r
        self.scale = 1.0                                                   # 推理时可调的 LoRA 强度 s

    def forward(self, x):
        delta = (x @ self.lora_A.t()) @ self.lora_B.t()                    # B A x，不显式算 d×k 的矩阵
        return self.base(x) + self.scale * self.scaling * delta

    def delta_weight(self):
        return self.scaling * self.lora_B @ self.lora_A                    # ΔW = (α/r) B A，[d, k]


# ---- 3.2 卷积层（LoCon） -------------------------------------------------------------------
class LoRAConv2d(nn.Module):
    """A 是 r 个输出通道的 k×k 卷积，B 是 1×1 卷积；ΔW 的秩 ≤ r。"""

    def __init__(self, base: nn.Conv2d, r=4, alpha=4.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_A = nn.Conv2d(base.in_channels, r, base.kernel_size, base.stride, base.padding, bias=False)
        self.lora_B = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)                                 # B = 0 -> 初始 ΔW = 0
        self.scaling = alpha / r
        self.scale = 1.0

    def forward(self, x):
        return self.base(x) + self.scale * self.scaling * self.lora_B(self.lora_A(x))

    def delta_weight(self):
        # [out, r, 1, 1] 和 [r, in, kh, kw] 相乘 -> [out, in, kh, kw]
        return self.scaling * torch.einsum("or,rikl->oikl", self.lora_B.weight[:, :, 0, 0], self.lora_A.weight)


# ---- 3.3 注入、保存、合并 -------------------------------------------------------------------
def inject_lora(model, r=4, alpha=4.0):
    """把 model 里所有 Linear / Conv2d 原地替换成 LoRA 层；先冻结整个模型。
    ConvTranspose2d 不是 Conv2d 的子类、Embedding 也不是 Linear，所以这两类不加 LoRA。"""
    model.requires_grad_(False)
    for name, child in model.named_children():
        if isinstance(child, nn.Linear):
            setattr(model, name, LoRALinear(child, r, alpha))
        elif isinstance(child, nn.Conv2d):
            setattr(model, name, LoRAConv2d(child, r, alpha))
        else:
            inject_lora(child, r, alpha)                                   # 递归进子模块
    return model


def lora_modules(model):
    return [m for m in model.modules() if isinstance(m, (LoRALinear, LoRAConv2d))]


def set_lora_scale(model, scale):
    for m in lora_modules(model):
        m.scale = scale


def lora_state_dict(model):
    """只保存 LoRA 参数：r = 4 时约 100 KB，整个底模是 1.85 MB。"""
    return {k: v for k, v in model.state_dict().items() if "lora_" in k}


@torch.no_grad()
def merge_lora(model):
    """W ← W0 + s · ΔW，再把 LoRA 层换回普通层。"""
    for parent in model.modules():
        for name, child in parent.named_children():
            if isinstance(child, (LoRALinear, LoRAConv2d)):
                child.base.weight += child.scale * child.delta_weight()
                setattr(parent, name, child.base)
    return model


# ---- 实验 -------------------------------------------------------------------------------
CONFIGS = {"full": None, "r1": 1, "r4": 4, "r16": 16}       # None = 全量微调


def line_art(x):
    """线稿风格的训练目标：Canny 边缘（白线黑底），{0,1} -> [-1, 1]。"""
    return canny(x) * 2 - 1


def build(name):
    model = load_base(frozen=False)
    r = CONFIGS[name]
    if r is None:
        model.train()
        return model, 1e-4                                   # 全量微调：小学习率
    inject_lora(model, r=r, alpha=r)                         # α = r -> scaling = 1
    return model, 1e-3                                       # LoRA 的学习率要单独设，通常大一个量级


@torch.no_grad()
def val_loss(model, val):
    """固定 t 和噪声的去噪损失，不同方法 / 不同步数之间可以直接比。"""
    model.eval()
    x0, y, t, noise, sched = val
    a = sched["sqrt_alpha_bars"][t].view(-1, 1, 1, 1)
    s = sched["sqrt_one_minus_alpha_bars"][t].view(-1, 1, 1, 1)
    return F.mse_loss(model(a * x0 + s * noise, t, y), noise).item()


@torch.no_grad()
def sample_per_class(model, x_T, sched, w=3.0):
    """每类一张，DDIM 50 步，CFG w = 3；所有方法用同一个 x_T。"""
    model.eval()
    y = torch.arange(NUM_CLASSES)
    return ddim_sample(lambda x, t: predict_noise(model, x, t, y, w), x_T, sched, num_steps=50)


def run(name, data, val, x_T, steps=1000):
    torch.manual_seed(0)
    x_line, y_train, sched = data
    model, lr = build(name)
    n_train = count_trainable(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    curve, t0 = [(0, val_loss(model, val))], time.time()
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(0, len(x_line), (64,))
        x0, y = x_line[idx], drop_labels(y_train[idx], 0.1)
        t = torch.randint(0, sched["betas"].shape[0], (64,))
        x_t, noise = q_sample(x0, t, sched)
        loss = F.mse_loss(model(x_t, t, y), noise)           # 训练时强度 s 一直是 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0:
            curve.append((step, val_loss(model, val)))
            print(f"[{name}] step {step:4d}  val {curve[-1][1]:.4f}  {time.time() - t0:.0f}s", flush=True)
    state = lora_state_dict(model) if CONFIGS[name] else model.state_dict()
    torch.save(state, OUT / f"lora_{name}.pt")
    size_kb = sum(v.numel() * 4 for v in state.values()) / 1024
    result = {"trainable": n_train, "file_kb_fp32": round(size_kb, 1), "val_curve": curve,
              "minutes": round((time.time() - t0) / 60, 1)}
    samples = {"s=1": sample_per_class(model, x_T, sched)}

    if name == "r4":                                         # 4.1 节的强度扫描 + 3.3 节的几个检查
        base = load_base()
        with torch.no_grad():
            x, t, y = torch.randn(4, 1, 28, 28), torch.tensor([1, 50, 100, 200]), torch.tensor([0, 1, 2, 10])
            set_lora_scale(model, 0.0)
            result["s0_equals_base"] = bool(torch.equal(model(x, t, y), base(x, t, y)))
            for s in [0.0, 0.25, 0.5, 0.75]:
                set_lora_scale(model, s)
                samples[f"s={s}"] = sample_per_class(model, x_T, sched)
            set_lora_scale(model, 1.0)
            out_lora = sample_per_class(model, x_T, sched)
            merged = merge_lora(copy.deepcopy(model))       # 合并后没有 LoRA 层了
            result["merge_max_diff"] = (sample_per_class(merged, x_T, sched) - out_lora).abs().max().item()
            result["lora_layers_after_merge"] = len(lora_modules(merged))
            # 多个 LoRA 线性相加（第 9 节）：先以 0.5 合并一次，再把 0.5·ΔW 加一次，应等于以 1.0 合并
            half = copy.deepcopy(model)
            set_lora_scale(half, 0.5)
            twice = merge_lora(copy.deepcopy(half))                      # W0 + 0.5 ΔW
            for n, m in half.named_modules():
                if isinstance(m, (LoRALinear, LoRAConv2d)):
                    twice.get_submodule(n).weight += m.scale * m.delta_weight()   # + 0.5 ΔW
            result["two_half_vs_one_max_diff"] = (twice(x, t, y) - merged(x, t, y)).abs().max().item()
    torch.save(samples, OUT / f"lora_{name}_samples.pt")
    return result


def main(args):
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    sched = schedule()
    x_train, y_train = load_fmnist("train")
    x_line = line_art(x_train)                               # 新风格的训练集
    x_test, y_test = load_fmnist("test")
    g = torch.Generator().manual_seed(0)
    val = (line_art(x_test[:512]), y_test[:512], torch.randint(0, 300, (512,), generator=g),
           torch.randn(512, 1, 28, 28, generator=g), sched)
    x_T = torch.randn(NUM_CLASSES, 1, 28, 28, generator=torch.Generator().manual_seed(7))

    log_path = OUT / "lora.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    log["base_val"] = val_loss(load_base(), val)             # 底模在线稿上的损失（页面：0.224）
    for name in ([args.only] if args.only else CONFIGS):
        log[name] = run(name, (x_line, y_train, sched), val, x_T, args.steps)
        log_path.write_text(json.dumps(log, indent=1))
    torch.save({"real": x_line[[int((y_train == c).nonzero()[0]) for c in range(NUM_CLASSES)]]},
               OUT / "lora_real.pt")
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "val_curve"})
                      for k, v in log.items()}, indent=1))


def figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    real = torch.load(OUT / "lora_real.pt")["real"]
    r4 = torch.load(OUT / "lora_r4_samples.pt")
    keys = ["s=0.0", "s=0.25", "s=0.5", "s=0.75", "s=1"]
    save_grid([r4[k] for k in keys] + [real], OUT / "lora_scale_sweep.png", keys + ["real"])
    names = [n for n in CONFIGS if (OUT / f"lora_{n}_samples.pt").exists()]
    save_grid([torch.load(OUT / f"lora_{n}_samples.pt")["s=1"] for n in names], OUT / "lora_vs_full.png", names)
    log = json.loads((OUT / "lora.json").read_text())
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for n in names:
        steps, vals = zip(*log[n]["val_curve"])
        ax.plot(steps, vals, label=f"{n} ({log[n]['trainable']:,} params)")
    ax.set_xlabel("training step"), ax.set_ylabel("line-art val loss"), ax.set_yscale("log"), ax.legend()
    fig.tight_layout(), fig.savefig(OUT / "lora_val_curves.png", dpi=120)
    print("figures written to", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(CONFIGS))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--figs", action="store_true")
    a = ap.parse_args()
    figs() if a.figs else main(a)
