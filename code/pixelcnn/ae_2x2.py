"""AutoEncoder on the 2x2 three-colour (red, green, blue) example (generative-models, Sec 5.4).

Reconstruction is perfect, but the 5000 training codes occupy only 3 points of
the 2-D latent space. Decoding a random z mostly gives images that are not one
of the 3 solid colours, so the AutoEncoder alone cannot be used to sample.
Runs in about 2 s on CPU.
"""
import torch
import torch.nn as nn

palette = torch.tensor([[255, 0, 0], [0, 255, 0], [0, 0, 255]]).float() / 255   # 红、绿、蓝


def make_data(n=5000):
    """和 4.1 相同的图，缩放到 [0, 1]：[n, 12]，4 个像素同色。"""
    colour = torch.randint(0, len(palette), (n,))
    return palette[colour].repeat(1, 4)


class AutoEncoder(nn.Module):
    """12 -> 2 -> 12，最后一层 sigmoid 把输出限制在 (0, 1)。"""

    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(12, 64), nn.ReLU(), nn.Linear(64, 2))
        self.dec = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 12), nn.Sigmoid())

    def forward(self, x):
        return self.dec(self.enc(x))


def train(model, x, steps=1001, batch_size=256, lr=3e-3):
    """只要求“编码再解码能还原”，即式 (6)。"""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        batch = x[torch.randint(0, len(x), (batch_size,))]
        loss = 0.5 * ((model(batch) - batch) ** 2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0:
            print(f"step {step:4d}  recon loss {loss.item():.5f}")


def is_valid(img, tol=0.1):
    """4 个像素都离同一种颜色足够近（每个通道差小于 0.1，约 25 / 255），才算一张“合理”的图。"""
    px = img.view(-1, 4, 1, 3)
    close = ((px - palette).abs().amax(-1) < tol).all(1)          # [B, 3 种颜色]
    return close.any(-1)


@torch.no_grad()
def inspect_latent(model, x):
    # 3 种图各自的 latent。训练集里只有 3 种不同的图，所以 5000 个 latent 只占 3 个点。
    codes = model.enc(palette.repeat(1, 4))
    for name, z in zip(["red", "green", "blue"], codes):
        print(f"z({name:6s}) = ({z[0]:6.2f}, {z[1]:6.2f})")
    print(f"distinct training codes: {torch.unique(model.enc(x).round(decimals=4), dim=0).shape[0]}")

    # 不知道 latent 的分布，只能猜一个：从标准高斯采样，或者在 3 个点围成的矩形里均匀采样。
    z_prior = torch.randn(10000, 2)
    lo, hi = codes.min(0).values, codes.max(0).values
    z_box = lo + (hi - lo) * torch.rand(10000, 2)
    print(f"valid images, z ~ N(0, I):         {is_valid(model.dec(z_prior)).float().mean():.1%}")
    print(f"valid images, z uniform in the box: {is_valid(model.dec(z_box)).float().mean():.1%}")

    # 红和蓝两个 latent 的中点：落在两点之间的空白处。
    mid = model.dec((codes[0] + codes[2])[None] / 2).view(4, 3) * 255
    print("decode midpoint of red and blue:", mid.round().int().tolist())


def main():
    torch.manual_seed(0)
    x = make_data()
    model = AutoEncoder()
    train(model, x)
    inspect_latent(model, x)


if __name__ == "__main__":
    main()
