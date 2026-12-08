"""AutoEncoder on the 2x2 four-colour example (generative-models, Sec 5.4).

Reconstruction is perfect, but the 5000 training codes occupy only 4 points of
the 2-D latent space. Decoding a random z mostly gives images that are not one
of the 4 solid colours, so the AutoEncoder alone cannot be used to sample.
Runs in about 2 s on CPU.
"""
import torch
import torch.nn as nn

torch.manual_seed(0)

# ---------- data: same images as fvbn_2x2.py, scaled to [0, 1] ----------
palette = torch.tensor([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]]).float() / 255
colour = torch.randint(0, 4, (5000,))
x = palette[colour].repeat(1, 4)                                  # [N, 12]

# ---------- model: 12 -> 2 -> 12 ----------
enc = nn.Sequential(nn.Linear(12, 64), nn.ReLU(), nn.Linear(64, 2))
dec = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 12), nn.Sigmoid())
opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=3e-3)

for step in range(1001):
    batch = x[torch.randint(0, len(x), (256,))]
    loss = 0.5 * ((dec(enc(batch)) - batch) ** 2).sum(1).mean()   # MSE, eq. (6)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 250 == 0:
        print(f"step {step:4d}  recon loss {loss.item():.5f}")


def is_valid(img, tol=0.1):
    """True if all 4 pixels are within tol of the same palette colour."""
    px = img.view(-1, 4, 1, 3)
    close = ((px - palette).abs().amax(-1) < tol).all(1)          # [B, 4 colours]
    return close.any(-1)


with torch.no_grad():
    codes = enc(palette.repeat(1, 4))                             # latent of each colour
    for name, z in zip(["red", "green", "blue", "yellow"], codes):
        print(f"z({name:6s}) = ({z[0]:6.2f}, {z[1]:6.2f})")
    print(f"distinct training codes: {torch.unique(enc(x).round(decimals=4), dim=0).shape[0]}")

    z_prior = torch.randn(10000, 2)
    lo, hi = codes.min(0).values, codes.max(0).values
    z_box = lo + (hi - lo) * torch.rand(10000, 2)
    print(f"valid images, z ~ N(0, I):         {is_valid(dec(z_prior)).float().mean():.1%}")
    print(f"valid images, z uniform in the box: {is_valid(dec(z_box)).float().mean():.1%}")

    mid = dec((codes[0] + codes[2])[None] / 2).view(4, 3) * 255   # halfway red -> blue
    print("decode midpoint of red and blue:", mid.round().int().tolist())
