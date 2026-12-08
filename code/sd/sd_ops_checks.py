"""Runnable checks for the "common inference operations" chapter of the Stable Diffusion post.

Pure PyTorch, CPU, no pretrained weights:
  1. negative prompt = replace the unconditional CFG branch
  2. img2img: which scheduler timesteps a given strength uses (diffusers get_timesteps logic)
  3. inpainting: one mask-blend step, and the 9-channel conv_in with zero-initialised extra channels
  4. textual inversion: only the new embedding row receives gradient

    python code/sd/sd_ops_checks.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- 1. negative prompt
def predict_noise_with_cfg(latents, t, cfg_embeddings, unet, scheduler, guidance_scale):
    model_input = torch.cat([latents, latents], dim=0)
    model_input = scheduler.scale_model_input(model_input, t)
    noise = unet(model_input, t, encoder_hidden_states=cfg_embeddings).sample
    eps_uncond, eps_cond = noise.chunk(2)
    return eps_uncond + guidance_scale * (eps_cond - eps_uncond)


class FakeUNet:  # 输出 = latent + 文本条件的均值，便于区分分支
    class Out:
        def __init__(self, sample): self.sample = sample

    def __call__(self, sample, t, encoder_hidden_states):
        return self.Out(sample + encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1))


class IdentityScheduler:
    def scale_model_input(self, x, t): return x


def check_negative_prompt():
    torch.manual_seed(0)
    fake_clip = {"": 0.0, "a cat": 1.0, "blurry": -0.5}          # 每个 prompt 一个常数向量
    enc = lambda p: torch.full((1, 77, 768), fake_clip[p])
    latents = torch.randn(1, 4, 8, 8)
    unet, sched, w = FakeUNet(), IdentityScheduler(), 7.5

    eps_u = unet(latents, 0, enc("")).sample
    eps_c = unet(latents, 0, enc("a cat")).sample
    eps_n = unet(latents, 0, enc("blurry")).sample

    cfg_empty = predict_noise_with_cfg(latents, 0, torch.cat([enc(""), enc("a cat")]), unet, sched, w)
    cfg_neg = predict_noise_with_cfg(latents, 0, torch.cat([enc("blurry"), enc("a cat")]), unet, sched, w)
    assert torch.allclose(cfg_neg, eps_n + w * (eps_c - eps_n))
    assert torch.allclose(cfg_neg - cfg_empty, -(w - 1) * (eps_n - eps_u))
    print("neg-prompt shift:", round((cfg_neg - cfg_empty).mean().item(), 3),
          "= -(w-1)*(eps_neg-eps_u):", round((-(w - 1) * (eps_n - eps_u)).mean().item(), 3))
    # neg-prompt shift: 3.25 = -(w-1)*(eps_neg-eps_u): 3.25


# ---------------------------------------------------------------- 2. img2img strength
def ddim_timesteps(num_inference_steps, num_train_timesteps=1000, steps_offset=1):
    """SD 1.5 的 DDIMScheduler（timestep_spacing="leading"）：50 步时是 [981, 961, ..., 1]。"""
    step_ratio = num_train_timesteps // num_inference_steps
    return torch.arange(num_inference_steps - 1, -1, -1) * step_ratio + steps_offset


def img2img_timesteps(num_inference_steps, strength):
    """和 diffusers 的 StableDiffusionImg2ImgPipeline.get_timesteps 相同。"""
    timesteps = ddim_timesteps(num_inference_steps)
    init_timestep = min(int(num_inference_steps * strength), num_inference_steps)
    t_start = max(num_inference_steps - init_timestep, 0)
    return timesteps[t_start:]


def check_img2img():
    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
    abar = torch.cumprod(1 - betas, dim=0)
    for s in [0.3, 0.5, 0.75, 1.0]:
        ts = img2img_timesteps(50, s)
        print(f"strength={s}: {len(ts)} steps, start t={ts[0].item()}, "
              f"sqrt(abar)={abar[ts[0]].sqrt().item():.3f}")
    # strength=0.3: 15 steps, start t=281, sqrt(abar)=0.789
    # strength=0.5: 25 steps, start t=481, sqrt(abar)=0.550
    # strength=0.75: 37 steps, start t=721, sqrt(abar)=0.266
    # strength=1.0: 50 steps, start t=981, sqrt(abar)=0.076
    assert len(img2img_timesteps(50, 0.75)) == 37 and img2img_timesteps(50, 1.0)[0] == 981
    assert len(img2img_timesteps(50, 0.01)) == 0          # strength 太小：一步都不走


# ---------------------------------------------------------------- 3. inpainting
def add_noise(z0, noise, t, abar):
    a = abar[t].view(-1, 1, 1, 1)
    return a.sqrt() * z0 + (1 - a).sqrt() * noise


def check_inpainting():
    torch.manual_seed(0)
    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2
    abar = torch.cumprod(1 - betas, dim=0)

    mask_img = torch.zeros(1, 1, 512, 512)
    mask_img[..., 128:384, 192:448] = 1.0                      # 1 = 要重画的区域
    mask = F.interpolate(mask_img, size=(64, 64))              # 最近邻缩到 latent 大小，[1, 1, 64, 64]
    z0_known = torch.randn(1, 4, 64, 64)                       # 原图的 latent（已乘 scaling factor）
    noise = torch.randn(1, 4, 64, 64)                          # 整个循环共用的一份噪声

    t_next = 721
    z_gen = torch.randn(1, 4, 64, 64)                          # 假装是 scheduler.step 刚给出的 z_{t_next}
    z_known = add_noise(z0_known, noise, torch.tensor([t_next]), abar)
    z_blend = mask * z_gen + (1 - mask) * z_known
    assert z_blend.shape == (1, 4, 64, 64)
    assert torch.equal(z_blend[..., 0, 0], z_known[..., 0, 0])        # 洞外：原图加噪
    assert torch.equal(z_blend[..., 32, 40], z_gen[..., 32, 40])      # 洞内：模型生成
    print("mask latent:", tuple(mask.shape), "hole fraction:", mask.mean().item())
    # mask latent: (1, 1, 64, 64) hole fraction: 0.25

    # 专用 inpainting U-Net：conv_in 从 4 通道扩到 9 通道，新加的 5 个通道零初始化
    conv4 = nn.Conv2d(4, 320, 3, padding=1)
    conv9 = nn.Conv2d(9, 320, 3, padding=1)
    with torch.no_grad():
        conv9.weight.zero_()
        conv9.weight[:, :4] = conv4.weight                     # 带噪 latent 的 4 个通道沿用原权重
        conv9.bias.copy_(conv4.bias)
    masked_image_latents = z0_known * (1 - mask)               # 示意；真实做法是先挖洞再过 VAE 编码器
    x9 = torch.cat([z_gen, mask, masked_image_latents], dim=1)   # diffusers 的顺序：4 + 1 + 4
    assert x9.shape == (1, 9, 64, 64)
    assert torch.allclose(conv9(x9), conv4(z_gen), atol=1e-6)    # 初始化时和原 U-Net 完全一样
    print("conv_in weight:", tuple(conv4.weight.shape), "->", tuple(conv9.weight.shape))
    # conv_in weight: (320, 4, 3, 3) -> (320, 9, 3, 3)


# ---------------------------------------------------------------- 4. textual inversion
def check_textual_inversion():
    torch.manual_seed(0)
    V, d = 1000, 32                                            # 玩具词表和宽度
    token_embedding = nn.Embedding(V, d).requires_grad_(False)  # 冻结的原词表
    encoder = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=64, batch_first=True,
                                         dropout=0.0).requires_grad_(False)   # 冻结的“文本编码器”
    init_id = 7                                                # 用一个粗略的类别词（如 “dog”）初始化
    v_star = nn.Parameter(token_embedding.weight[init_id].clone())   # S* 的向量，唯一可训练的参数
    S_STAR = V                                                 # 新 token 的下标排在原词表之后

    def embed(ids):
        table = torch.cat([token_embedding.weight, v_star[None]], dim=0)   # [V+1, d]
        return F.embedding(ids, table)

    ids = torch.tensor([[1, 2, S_STAR, 3]])                    # “a photo of S* ...”
    target = torch.randn(1, 4, d)                              # 代替“去噪损失”的玩具目标
    opt = torch.optim.Adam([v_star], lr=5e-2)
    losses = []
    for _ in range(200):
        loss = F.mse_loss(encoder(embed(ids)), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert token_embedding.weight.grad is None
    assert all(p.grad is None for p in encoder.parameters())
    assert v_star.grad is not None and v_star.grad.abs().sum() > 0
    print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}; trainable params: {v_star.numel()}")
    # loss 2.030 -> 1.300; trainable params: 32
    ids_plain = torch.tensor([[1, 2, 3]])                      # 不含 S* 的 prompt
    assert torch.equal(embed(ids_plain), token_embedding(ids_plain))


if __name__ == "__main__":
    check_negative_prompt()
    check_img2img()
    check_inpainting()
    check_textual_inversion()
    print("all checks passed")
