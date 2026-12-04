"""IP-Adapter 篇的实验：在 Tiny U-Net 上对比“拼接”和“解耦 cross-attention”，并扫描 λ（A100 约 15 分钟）。

博客：https://chaowang15.github.io/deep-learning/ip-adapter/

和 SD 1.5 的对应（第 2、4、5 节）：
    文本编码器  → 每个类别 4 个可学习的“文本 token”（类别 id 10 = 空串 ∅），c_t: [B, 4, 64]
    CLIP 图像编码器 → 在 FashionMNIST 上预训练的小 CNN 分类器，取 128 维全局特征 e_img（冻结）
    U-Net 里的 cross-attention → Tiny U-Net 的 14×14 中层和 28×28 解码层各一个，x = attn2(norm(x), ctx) + x
    ImageProjModel / IPCrossAttention → 和第 5.1 节同一份代码，只是维度变小

实验：
    0. 底模：类别只通过 cross-attention 进入网络，4000 步，10% 丢类别（CFG）；
    1. 两种注入方式，都冻结底模，参考图 = 目标图本身，6.2 节的 5% / 5% / 5% 丢弃，AdamW 1e-4、wd 0.01：
         concat     图像 token 拼在文本 token 后面，走原来的 W_k、W_v 和同一个 softmax，只训练投影层；
         decoupled  第 5.1 节的 IPCrossAttention：共用 Q，新的 W_k'、W_v'（用 W_k、W_v 初始化）+ 单独的 softmax；
    2. 检查：λ = 0 时解耦模型的输出和底模的最大绝对误差；
    3. 评估（DDIM 20 步，CFG w = 3，负分支 = 空文本 + 全零图像嵌入，固定 x_T）：
         mismatch  参考图是类别 A，文本是另一个类别 B：
                   Reference Alignment = 生成图和参考图特征的余弦相似度（独立训练的评测网络；条件编码器的结果也记下）
                   Class Adherence     = 独立分类器把生成图判成 B 的比例；另记判成 A 的比例
         match     文本就是参考图自己的类别：在同类 1000 张测试图里按评测网络特征检索，参考图排进前 5 的比例
                   （排除“只像这一类”的因素，看有没有传过去个体的细节；随机水平 0.5%）
       λ ∈ {0, 0.25, 0.5, 0.75, 1, 1.5}；拼接没有 λ，只有一个点。

用法：
    python ip_adapter.py --device cuda    # 全部，结果 ../../assets/ip-adapter/，checkpoint 在 outputs/
    python ip_adapter.py --figs           # 只用已有的 json 和 outputs/ip_samples.pt 重画
    python ip_adapter.py --attn-share     # 拼接模型里图像 token 分到的注意力比例，写进 json
"""
import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared import OUT, NUM_CLASSES, T, ddim_sample, load_fmnist, schedule, sinusoidal_timestep_embedding
from src.unet import TimeResBlock

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "ip-adapter"
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]
CTX, N_TEXT, N_IMG, EMB = 64, 4, 4, 128          # token 维度、文本 / 图像 token 数、图像嵌入维度
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
CFG_W, DDIM_STEPS = 3.0, 20


# ---- 底模：类别只走 cross-attention 的 Tiny U-Net ----------------------------------------------
class CrossAttention(nn.Module):
    """多头 cross-attention：Q 来自 U-Net 特征，K、V 来自 context；不含残差（易错点 1）。"""

    def __init__(self, dim, context_dim=CTX, heads=4):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(context_dim, dim, bias=False)
        self.to_v = nn.Linear(context_dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def split_heads(self, x):                                  # [B, N, h*d] -> [B, h, N, d]
        return x.view(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x, context):
        q, k, v = self.split_heads(self.to_q(x)), self.split_heads(self.to_k(context)), \
            self.split_heads(self.to_v(context))
        w = (q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)).softmax(dim=-1)
        return self.to_out((w @ v).transpose(1, 2).reshape(x.shape))


class CrossAttnBlock(nn.Module):
    """SD 的 BasicTransformerBlock 里和条件有关的那一半：x = attn2(norm2(x), context) + x。"""

    def __init__(self, dim):
        super().__init__()
        self.norm2, self.attn2 = nn.LayerNorm(dim), CrossAttention(dim)

    def forward(self, h, context):
        B, C, H, W = h.shape
        x = h.flatten(2).transpose(1, 2)                       # [B, HW, C]
        x = self.attn2(self.norm2(x), context) + x
        return x.transpose(1, 2).reshape(B, C, H, W)


class TextTinyUNet(nn.Module):
    """DDPM 篇的 Tiny U-Net（base 48），类别不再加到时间嵌入上，而是变成 4 个 token 走 cross-attention。"""

    def __init__(self, c=48, time_dim=128):
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.text_embedding = nn.Embedding(NUM_CLASSES + 1, N_TEXT * CTX)     # “文本编码器”，id 10 = ∅
        self.encoder = TimeResBlock(1, c, time_dim)
        self.down = nn.Conv2d(c, 2 * c, 4, stride=2, padding=1)
        self.bottleneck = TimeResBlock(2 * c, 2 * c, time_dim)
        self.xattn_mid = CrossAttnBlock(2 * c)                                # 14×14
        self.up = nn.ConvTranspose2d(2 * c, c, 4, stride=2, padding=1)
        self.decoder = TimeResBlock(2 * c, c, time_dim)
        self.xattn_up = CrossAttnBlock(c)                                     # 28×28
        self.output = nn.Conv2d(c, 1, 3, padding=1)

    def text_tokens(self, labels):                                            # [B] -> [B, 4, 64]
        return self.text_embedding(labels).view(-1, N_TEXT, CTX)

    def forward(self, x_t, t, context):
        temb = self.time_mlp(sinusoidal_timestep_embedding(t, self.time_dim))
        skip = self.encoder(x_t, temb)
        h = self.xattn_mid(self.bottleneck(self.down(skip), temb), context)
        h = self.decoder(torch.cat([self.up(h), skip], 1), temb)
        return self.output(self.xattn_up(h, context))


# ---- 第 5.1 节：投影层和解耦 cross-attention（同一份代码，维度换成这里的） -----------------------
class ImageProjModel(nn.Module):
    """图像嵌入 [B, 128] → 4 个图像 token [B, 4, 64]"""

    def __init__(self, image_embed_dim=EMB, cross_attention_dim=CTX, num_tokens=N_IMG):
        super().__init__()
        self.num_tokens, self.dim = num_tokens, cross_attention_dim
        self.proj = nn.Linear(image_embed_dim, num_tokens * cross_attention_dim)
        self.norm = nn.LayerNorm(cross_attention_dim)

    def forward(self, image_embeds):
        return self.norm(self.proj(image_embeds).view(-1, self.num_tokens, self.dim))


class IPCrossAttention(nn.Module):
    """解耦 cross-attention：同一个 Q，文本和图像各用自己的 K、V，结果相加"""

    def __init__(self, base_attn, image_context_dim=CTX, num_tokens=N_IMG, scale=1.0):
        super().__init__()
        self.base = base_attn.requires_grad_(False)
        dim = base_attn.to_q.out_features
        dev = base_attn.to_k.weight.device
        self.to_k_ip = nn.Linear(image_context_dim, dim, bias=False, device=dev)
        self.to_v_ip = nn.Linear(image_context_dim, dim, bias=False, device=dev)
        with torch.no_grad():
            self.to_k_ip.weight.copy_(base_attn.to_k.weight)
            self.to_v_ip.weight.copy_(base_attn.to_v.weight)
        self.num_tokens, self.scale = num_tokens, scale

    def attend(self, q, k, v):
        b = self.base
        k, v = b.split_heads(k), b.split_heads(v)
        weights = (q @ k.transpose(-2, -1) / math.sqrt(b.head_dim)).softmax(dim=-1)
        return weights @ v

    def forward(self, x, context):
        text, image = context[:, :-self.num_tokens], context[:, -self.num_tokens:]
        b = self.base
        q = b.split_heads(b.to_q(x))
        out_text = self.attend(q, b.to_k(text), b.to_v(text))
        out_image = self.attend(q, self.to_k_ip(image), self.to_v_ip(image))
        out = out_text + self.scale * out_image                  # Z = Z_text + λ·Z_image
        return b.to_out(out.transpose(1, 2).reshape(x.shape))    # 不在这里加残差


def install_ip_adapter(unet, scale=1.0):
    unet.requires_grad_(False)
    new = []
    for m in unet.modules():
        if isinstance(m, CrossAttnBlock):
            m.attn2 = IPCrossAttention(m.attn2, scale=scale)
            new.append(m.attn2)
    return new


def set_ip_scale(unet, scale):
    for m in unet.modules():
        if isinstance(m, IPCrossAttention):
            m.scale = scale


# ---- “CLIP 图像编码器”和独立的评测网络 -------------------------------------------------------
class FashionCNN(nn.Module):
    def __init__(self, width=32, dim=EMB):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(width, 2 * width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(2 * width * 49, dim), nn.ReLU())
        self.head = nn.Linear(dim, NUM_CLASSES)

    def embed(self, x):                                       # 全局特征（相当于 image_embeds）
        return self.features(x)

    def forward(self, x):
        return self.head(self.embed(x))


def train_cnn(width, dim, seed, data, dev, epochs=4):
    torch.manual_seed(seed)
    (x, y), (xt, yt) = data
    net = FashionCNN(width, dim).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(x), device=dev)
        for i in range(0, len(x), 256):
            idx = perm[i:i + 256]
            loss = F.cross_entropy(net(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    net.eval().requires_grad_(False)
    with torch.no_grad():
        acc = (torch.cat([net(xt[i:i + 1000]).argmax(1) for i in range(0, len(xt), 1000)]) == yt).float().mean()
    return net, acc.item()


# ---- 训练 --------------------------------------------------------------------------------------
def q_sample(x0, t, sched):
    noise = torch.randn_like(x0)
    a = sched["sqrt_alpha_bars"][t].view(-1, 1, 1, 1)
    s = sched["sqrt_one_minus_alpha_bars"][t].view(-1, 1, 1, 1)
    return a * x0 + s * noise, noise


def train_base(x, y, sched, dev, steps=4000, batch=128, lr=1e-3, p_drop=0.1):
    torch.manual_seed(0)
    unet = TextTinyUNet().to(dev)
    opt = torch.optim.AdamW(unet.parameters(), lr=lr)
    losses = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(x), (batch,), device=dev)
        lab = torch.where(torch.rand(batch, device=dev) < p_drop, torch.full_like(y[idx], NUM_CLASSES), y[idx])
        t = torch.randint(0, T, (batch,), device=dev)
        x_t, noise = q_sample(x[idx], t, sched)
        loss = F.mse_loss(unet(x_t, t, unet.text_tokens(lab)), noise)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        losses.append(loss.item())
    unet.eval().requires_grad_(False)
    return unet, losses


def make_context(unet, proj, labels, embeds):
    """[文本 token (4) ; 图像 token (4)]；proj 为 None 时只有文本（底模）。"""
    text = unet.text_tokens(labels)
    return text if proj is None else torch.cat([text, proj(embeds)], 1)


def train_adapter(mode, base, enc, x, y, sched, dev, evalset, steps, batch=128, lr=1e-4, eval_every=None):
    """mode = "concat" 或 "decoupled"。返回 (unet, proj, curve)。"""
    torch.manual_seed(1)
    eval_every = eval_every or max(steps // 16, 1)
    unet, proj = copy.deepcopy(base), ImageProjModel().to(dev)
    unet.requires_grad_(False)
    params = list(proj.parameters())
    if mode == "decoupled":
        params += [p for m in install_ip_adapter(unet) for p in (m.to_k_ip.weight, m.to_v_ip.weight)]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    curve, losses, t0 = [], [], time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(x), (batch,), device=dev)
        x0, lab = x[idx], y[idx]
        with torch.no_grad():
            e = enc.embed(x0)                                   # 参考图 = 目标图本身（6.1 节）
        r = torch.rand(batch, device=dev)                       # 6.2 节：5% 丢图像、5% 丢文本、5% 都丢
        drop_img = (r < 0.05) | ((r >= 0.10) & (r < 0.15))
        drop_txt = (r >= 0.05) & (r < 0.15)
        e = torch.where(drop_img[:, None], torch.zeros_like(e), e)
        lab = torch.where(drop_txt, torch.full_like(lab, NUM_CLASSES), lab)
        t = torch.randint(0, T, (batch,), device=dev)
        x_t, noise = q_sample(x0, t, sched)
        loss = F.mse_loss(unet(x_t, t, make_context(unet, proj, lab, e)), noise)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        losses.append(loss.item())
        if step % eval_every == 0 or step == steps:
            m = evaluate(unet, proj, enc, evalset, sched, dev, scale=1.0, retrieval=False)
            curve.append({"step": step, "loss": sum(losses[-eval_every:]) / len(losses[-eval_every:]),
                          "seconds": round(time.time() - t0, 1), **m})
            print(f"{mode} step {step}  loss {curve[-1]['loss']:.4f}  match align {m['match_align']:.3f}  "
                  f"mismatch align {m['mismatch_align']:.3f}  adherence {m['mismatch_adherence']:.3f}", flush=True)
    proj.eval().requires_grad_(False)
    return unet, proj, curve


# ---- 采样和评估 --------------------------------------------------------------------------------
@torch.no_grad()
def generate(unet, proj, enc, labels, refs, x_T, sched, scale=1.0):
    """CFG：正分支 = (文本, 参考图)，负分支 = (∅, 全零嵌入)。proj 为 None 时是只有文本的底模。"""
    set_ip_scale(unet, scale)
    B = len(labels)
    e = enc.embed(refs)
    ctx = torch.cat([make_context(unet, proj, labels, e),
                     make_context(unet, proj, torch.full_like(labels, NUM_CLASSES), torch.zeros_like(e))])

    def eps_fn(x, t):
        out = unet(torch.cat([x, x]), torch.cat([t, t]).to(x.device), ctx)
        cond, unc = out[:B], out[B:]
        return unc + CFG_W * (cond - unc)
    return ddim_sample(eps_fn, x_T, sched, DDIM_STEPS).clamp(-1, 1)


def cos(a, b):
    return F.cosine_similarity(a, b, dim=-1)


@torch.no_grad()
def evaluate(unet, proj, enc, ev, sched, dev, scale=1.0, retrieval=True):
    """ev: build_evalset 的结果。返回 mismatch / match 两组指标。"""
    judge = ev["judge"]
    out = {}
    g = generate(unet, proj, enc, ev["mm_target"], ev["mm_refs"], ev["mm_xT"], sched, scale)
    pred = judge(g).argmax(1)
    out["mismatch_align"] = cos(judge.embed(g), judge.embed(ev["mm_refs"])).mean().item()
    out["mismatch_align_cond_encoder"] = cos(enc.embed(g), enc.embed(ev["mm_refs"])).mean().item()
    out["mismatch_adherence"] = (pred == ev["mm_target"]).float().mean().item()
    out["mismatch_ref_class_rate"] = (pred == ev["mm_ref_y"]).float().mean().item()
    g = generate(unet, proj, enc, ev["m_y"], ev["m_refs"], ev["m_xT"], sched, scale)
    fg = judge.embed(g)
    out["match_align"] = cos(fg, judge.embed(ev["m_refs"])).mean().item()
    out["match_adherence"] = (judge(g).argmax(1) == ev["m_y"]).float().mean().item()
    if retrieval:                                            # 在同类 1000 张图里，参考图排第几
        hits = []
        for i in range(len(g)):
            gal = ev["gallery"][ev["m_y"][i].item()]           # [1000, D]，包含参考图本身
            s = cos(fg[i:i + 1], gal)
            rank = (s > s[ev["m_gal_idx"][i]]).sum().item()
            hits.append(rank < 5)
        out["match_ref_top5"] = sum(hits) / len(hits)
    return out


def build_evalset(xt, yt, judge, dev, n=200, seed=123):
    g = torch.Generator().manual_seed(seed)
    ev = {"judge": judge}
    refs, ry = xt[:n], yt[:n]
    shift = torch.arange(n, device=dev) % (NUM_CLASSES - 1) + 1     # B ≠ A，所有组合轮流出现
    ev.update(mm_refs=refs, mm_ref_y=ry, mm_target=(ry + shift) % NUM_CLASSES,
              mm_xT=torch.randn(n, 1, 28, 28, generator=g).to(dev))
    m_refs, m_y = xt[n:2 * n], yt[n:2 * n]
    ev.update(m_refs=m_refs, m_y=m_y, m_xT=torch.randn(n, 1, 28, 28, generator=g).to(dev))
    with torch.no_grad():
        feats = torch.cat([judge.embed(xt[i:i + 1000]) for i in range(0, len(xt), 1000)])
    ev["gallery"], ev["m_gal_idx"] = {}, []
    for c in range(NUM_CLASSES):
        ev["gallery"][c] = feats[yt == c]
    pos = {c: (yt == c).nonzero().squeeze(1) for c in range(NUM_CLASSES)}
    for i in range(n, 2 * n):                                # 参考图在它那一类 gallery 里的下标
        ev["m_gal_idx"].append((pos[yt[i].item()] == i).nonzero().item())
    return ev


# ---- 主流程 ------------------------------------------------------------------------------------
def run(dev, steps, lr):
    t_all = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False      # 全程严格 FP32（见下面 λ = 0 检查的注释）
    torch.backends.cudnn.allow_tf32 = False
    x, y = (v.to(dev) for v in load_fmnist("train"))
    xt, yt = (v.to(dev) for v in load_fmnist("test"))
    sched = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in schedule().items()}
    res = {"device": dev, "gpu": torch.cuda.get_device_name() if dev.startswith("cuda") else "cpu",
           "torch": torch.__version__, "settings": {
               "base_steps": 4000, "adapter_steps": steps, "batch": 128, "adapter_lr": lr,
               "weight_decay": 0.01, "drop": "5% image / 5% text / 5% both", "cfg_w": CFG_W,
               "ddim_steps": DDIM_STEPS, "text_tokens": N_TEXT, "image_tokens": N_IMG, "context_dim": CTX,
               "image_embed_dim": EMB, "eval_pairs": 200}, "seconds": {}}

    t0 = time.time()
    enc, acc_enc = train_cnn(32, EMB, 0, ((x, y), (xt, yt)), dev)       # “CLIP 图像编码器”（冻结）
    judge, acc_judge = train_cnn(48, 256, 1, ((x, y), (xt, yt)), dev)   # 独立的分类器 / 评测网络
    res["encoder_test_acc"], res["judge_test_acc"] = acc_enc, acc_judge
    torch.save(enc.state_dict(), OUT / "ip_encoder.pt")
    res["seconds"]["encoders"] = round(time.time() - t0, 1)
    print(f"encoder acc {acc_enc:.4f}  judge acc {acc_judge:.4f}", flush=True)

    t0 = time.time()
    base, base_losses = train_base(x, y, sched, dev)
    res["seconds"]["base"] = round(time.time() - t0, 1)
    res["base_params"] = sum(p.numel() for p in base.parameters())
    res["base_final_loss"] = sum(base_losses[-250:]) / 250
    torch.save(base.state_dict(), OUT / "ip_base.pt")
    print(f"base {res['base_params']:,} params, loss {res['base_final_loss']:.4f}", flush=True)

    ev = build_evalset(xt, yt, judge, dev)
    res["base_eval"] = evaluate(base, None, enc, ev, sched, dev)          # 只有文本，没有参考图

    # λ = 0 检查：随机输入上，解耦模型 vs 底模。在 CPU 的 FP32 上比较（GPU 上切片后的 context
    # 会走另一条 kernel，TF32 / 累加顺序带来 1e-4 量级的差，和逻辑无关，所以 GPU 上的差另外记下）
    torch.manual_seed(0)
    z, tt = torch.randn(8, 1, 28, 28), torch.randint(0, T, (8,))
    lab, e = torch.randint(0, NUM_CLASSES + 1, (8,)), torch.randn(8, EMB)
    diffs = {}
    for where in ("cpu", dev):
        b = copy.deepcopy(base).to(where)
        probe, proj0 = copy.deepcopy(b), ImageProjModel().to(where)
        install_ip_adapter(probe)
        with torch.no_grad():
            ref = b(z.to(where), tt.to(where), b.text_tokens(lab.to(where)))
            ctx = make_context(probe, proj0, lab.to(where), e.to(where))
            set_ip_scale(probe, 0.0); d0 = (probe(z.to(where), tt.to(where), ctx) - ref).abs().max().item()
            set_ip_scale(probe, 1.0); d1 = (probe(z.to(where), tt.to(where), ctx) - ref).abs().mean().item()
        diffs[where] = (d0, d1)
    res["zero_scale_max_diff"], res["unit_scale_mean_abs_diff"] = diffs["cpu"]
    res["zero_scale_max_diff_gpu_fp32"] = diffs[dev][0]
    assert res["zero_scale_max_diff"] < 1e-6, diffs
    print(f"lambda=0 max diff cpu {diffs['cpu'][0]:.3e} / {dev} {diffs[dev][0]:.3e}; "
          f"lambda=1 mean diff {diffs['cpu'][1]:.3e}", flush=True)

    models = {}
    for mode in ("concat", "decoupled"):
        t0 = time.time()
        unet, proj, curve = train_adapter(mode, base, enc, x, y, sched, dev, ev, steps, lr=lr)
        res["seconds"][mode] = round(time.time() - t0, 1)
        n = sum(p.numel() for p in proj.parameters())
        if mode == "decoupled":
            n += sum(m.to_k_ip.weight.numel() + m.to_v_ip.weight.numel()
                     for m in unet.modules() if isinstance(m, IPCrossAttention))
        res[mode] = {"trainable_params": n, "curve": curve,
                     "final": evaluate(unet, proj, enc, ev, sched, dev, scale=1.0)}
        torch.save({"proj": proj.state_dict(), "unet": unet.state_dict()}, OUT / f"ip_adapter_{mode}.pt")
        models[mode] = (unet, proj)

    unet, proj = models["decoupled"]
    res["lambda_sweep"] = []
    for lam in LAMBDAS:
        m = evaluate(unet, proj, enc, ev, sched, dev, scale=lam)
        res["lambda_sweep"].append({"lambda": lam, **m})
        print(f"lambda {lam}: {m}", flush=True)

    # 样本网格：4 组 (参考图类别 A, 文本类别 B)
    pairs = [(7, 1), (1, 8), (8, 3), (9, 5)]                 # Sneaker→Trouser, Trouser→Bag, Bag→Dress, Boot→Sandal
    idx = [next(i for i in range(len(yt)) if yt[i] == a and i >= 400) for a, _ in pairs]
    refs, target = xt[idx], torch.tensor([b for _, b in pairs], device=dev)
    xT = torch.randn(len(idx), 1, 28, 28, generator=torch.Generator().manual_seed(7)).to(dev)
    cols = {"ref": refs}
    for lam in (0.0, 0.5, 1.0, 1.5):
        cols[f"lam{lam}"] = generate(unet, proj, enc, target, refs, xT, sched, lam)
    cu, cp = models["concat"]
    cols["concat"] = generate(cu, cp, enc, target, refs, xT, sched, 1.0)
    torch.save({"cols": {k: v.cpu() for k, v in cols.items()}, "pairs": pairs}, OUT / "ip_samples.pt")
    res["seconds"]["total"] = round(time.time() - t_all, 1)
    return res


def attention_share(dev, n=256):
    """拼接模型的每个 cross-attention 里，4 个图像 token 合起来分到的注意力（对所有位置、头平均）。

    第 4.4 节的数值示例：分数差不多时是 4 / (4 + 4) = 50%（SD 1.5 上是 4 / 81）。
    """
    x, y = (v.to(dev) for v in load_fmnist("train"))
    xt, yt = (v.to(dev) for v in load_fmnist("test"))
    if (OUT / "ip_encoder.pt").exists():
        enc = FashionCNN().to(dev); enc.load_state_dict(torch.load(OUT / "ip_encoder.pt")); enc.eval()
    else:                                                    # 旧的运行没存编码器：同一个种子重训
        enc, _ = train_cnn(32, EMB, 0, ((x, y), (xt, yt)), dev)
    unet = TextTinyUNet().to(dev).eval()
    ck = torch.load(OUT / "ip_adapter_concat.pt")
    unet.load_state_dict(ck["unet"])
    proj = ImageProjModel().to(dev).eval(); proj.load_state_dict(ck["proj"])
    sched = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in schedule().items()}
    shares = {}

    def hook(name):
        def f(mod, inp, out):
            q, k = mod.split_heads(mod.to_q(inp[0])), mod.split_heads(mod.to_k(inp[1]))
            w = (q @ k.transpose(-2, -1) / math.sqrt(mod.head_dim)).softmax(-1)
            shares[name] = w[..., N_TEXT:].sum(-1).mean().item()
        return f
    unet.xattn_mid.attn2.register_forward_hook(hook("mid_14x14"))
    unet.xattn_up.attn2.register_forward_hook(hook("up_28x28"))
    x0, lab = xt[:n], yt[:n]
    out = {}
    with torch.no_grad():
        for tv in (50, 150, 250):
            t = torch.full((n,), tv, device=dev)
            x_t, _ = q_sample(x0, t, sched)
            for tag, l in (("consistent", lab), ("conflict", (lab + 3) % NUM_CLASSES)):
                unet(x_t, t, make_context(unet, proj, l, enc.embed(x0)))
                out[f"{tag}_t{tv}"] = dict(shares)
    return out


# ---- 画图（纯英文标签） ------------------------------------------------------------------------
def figs(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    blue, orange, grey = "#2a6fdb", "#f79009", "#667085"
    sw = res["lambda_sweep"]; lam = [s["lambda"] for s in sw]; cc = res["concat"]["final"]

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    a = ax[0]
    a.plot(lam, [s["mismatch_align"] for s in sw], "o-", color=blue, label="Reference alignment (cos)")
    a.plot(lam, [s["mismatch_adherence"] for s in sw], "s-", color=orange, label="Text-class adherence")
    a.plot(lam, [s["mismatch_ref_class_rate"] for s in sw], "^--", color=grey, label="Judged as reference class")
    a.axhline(cc["mismatch_align"], color=blue, ls=":", lw=1)
    a.axhline(cc["mismatch_adherence"], color=orange, ls=":", lw=1)
    a.text(lam[-1], cc["mismatch_adherence"], " concat", color=orange, va="center", fontsize=8)
    a.text(lam[-1], cc["mismatch_align"], " concat", color=blue, va="center", fontsize=8)
    a.set_xlabel("IP-Adapter scale λ"); a.set_ylim(0, 1.02); a.grid(alpha=0.25)
    a.set_title("Reference from class A, text = class B", fontsize=10); a.legend(frameon=False, fontsize=8)
    a = ax[1]
    xs, ys = [s["mismatch_adherence"] for s in sw], [s["mismatch_align"] for s in sw]
    a.plot(xs, ys, "o-", color=blue, label="decoupled (λ sweep)")
    for s, xx, yy in zip(sw, xs, ys):
        a.annotate(f"λ={s['lambda']:g}", (xx, yy), textcoords="offset points", xytext=(5, 4), fontsize=8)
    a.plot([cc["mismatch_adherence"]], [cc["mismatch_align"]], "*", ms=13, color=orange, label="concat")
    be = res["base_eval"]
    a.plot([be["mismatch_adherence"]], [be["mismatch_align"]], "D", color=grey, label="base (text only)")
    a.set_xlabel("Text-class adherence"); a.set_ylabel("Reference alignment (cos)")
    a.set_title("Trade-off", fontsize=10); a.grid(alpha=0.25); a.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(ASSETS / "ip_adapter_lambda_sweep.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for mode, col in (("concat", orange), ("decoupled", blue)):
        cv = res[mode]["curve"]; st = [c["step"] for c in cv]
        ax[0].plot(st, [c["loss"] for c in cv], color=col, label=mode)
        ax[1].plot(st, [c["match_align"] for c in cv], color=col, label=mode)
        ax[2].plot(st, [c["mismatch_align"] for c in cv], color=col, label=f"{mode}: alignment")
        ax[2].plot(st, [c["mismatch_adherence"] for c in cv], color=col, ls="--", label=f"{mode}: adherence")
    ax[0].axhline(res["base_final_loss"], color=grey, ls=":", lw=1, label="base (text only)")
    ax[1].axhline(res["base_eval"]["match_align"], color=grey, ls=":", lw=1, label="base (text only)")
    for a, t in zip(ax, ["Training loss", "Alignment, text = own class (λ=1)",
                         "Text = other class (λ=1)"]):
        a.set_title(t, fontsize=10); a.set_xlabel("step"); a.grid(alpha=0.25); a.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(ASSETS / "ip_adapter_training.png", dpi=200); plt.close(fig)

    s = torch.load(OUT / "ip_samples.pt")
    cols, pairs = s["cols"], s["pairs"]
    names = [("ref", "Reference"), ("lam0.0", "λ = 0"), ("lam0.5", "λ = 0.5"), ("lam1.0", "λ = 1.0"),
             ("lam1.5", "λ = 1.5"), ("concat", "Concat")]
    fig, ax = plt.subplots(len(pairs), len(names), figsize=(1.5 * len(names) + 1.2, 1.55 * len(pairs)))
    for r, (a_, b_) in enumerate(pairs):
        for c, (k, title) in enumerate(names):
            a = ax[r][c]
            a.imshow(cols[k][r, 0].numpy(), cmap="gray", vmin=-1, vmax=1); a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(title, fontsize=10)
        ax[r][0].set_ylabel(f"ref: {CLASSES[a_]}\ntext: {CLASSES[b_]}", rotation=0, ha="right", va="center",
                            fontsize=9)
    fig.tight_layout(); fig.savefig(ASSETS / "ip_adapter_samples.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=20000, help="adapter 训练步数（两种方式相同）")
    ap.add_argument("--lr", type=float, default=1e-4, help="adapter 学习率（论文 1e-4）")
    ap.add_argument("--figs", action="store_true")
    ap.add_argument("--attn-share", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / "ip_adapter_results.json"
    if args.attn_share:
        res = json.load(open(path))
        res["concat_image_attention_share"] = attention_share(args.device)
        json.dump(res, open(path, "w"), indent=1)
        print(json.dumps(res["concat_image_attention_share"], indent=1))
        raise SystemExit
    if not args.figs:
        res = run(args.device, args.steps, args.lr)
        json.dump(res, open(path, "w"), indent=1)
    figs(json.load(open(path)))
    print("saved", ASSETS)
