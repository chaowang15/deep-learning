"""Smallest complete autoregressive (FVBN) model on 2x2 RGB images: 12 values, each a 256-way softmax.

Data: solid-colour images, colour uniform over red / green / blue / yellow, so the data entropy is ln 4.
The network sees the earlier values (later ones zeroed) plus a one-hot of the position it predicts.
CPU, about 10 seconds.

    python code/pixelcnn/fvbn_2x2.py
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
D, K = 12, 256                                                    # 12 values per image, 256 classes each

# ---------- data: uint8 images [N, 2, 2, 3] -> integer vectors [N, 12] ----------
palette = torch.tensor([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]])
colour = torch.randint(0, 4, (5000,))
imgs = palette[colour][:, None, None, :].expand(-1, 2, 2, -1)     # [N, 2, 2, 3], all 4 pixels the same
x = imgs.reshape(-1, D)                                           # raster order, R G B inside a pixel

# ---------- model: f_theta(x_<i, i) -> 256 logits for x_i ----------
net = nn.Sequential(nn.Linear(2 * D, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, K))
eye = torch.eye(D)
visible = torch.tril(torch.ones(D, D), diagonal=-1)               # row i: 1 for positions < i


def logits_all(x):
    """[B, 12] integer images -> [B, 12, 256] logits of p(x_i | x_<i) for every i at once."""
    B = x.shape[0]
    ctx = (x.float() / 255)[:, None, :] * visible                 # [B, 12, 12]: row i keeps only x_<i
    pos = eye.expand(B, D, D)                                     # [B, 12, 12]: row i is one-hot(i)
    return net(torch.cat([ctx, pos], dim=-1))                     # [B, 12, 256]


def nll(x):
    """Per-image negative log-likelihood -log p(x) = sum_i CE(logits_i, x_i), in nats."""
    lg = logits_all(x)
    return F.cross_entropy(lg.reshape(-1, K), x.reshape(-1), reduction="none").view(-1, D).sum(1)


# ---------- training: maximise likelihood = minimise mean NLL ----------
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
for step in range(501):
    batch = x[torch.randint(0, len(x), (256,))]
    loss = nll(batch).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}  NLL {loss.item():.3f} nats / image")

# ---------- evaluation ----------
with torch.no_grad():
    print(f"model NLL {nll(x).mean():.3f}   data entropy ln 4 = {math.log(4):.3f}")
    c = (x.view(-1, 4, 1, 3) == palette).all(-1).float().argmax(-1)       # [N, 4] colour index of each pixel
    freq = torch.stack([(c == k).float().mean(0) for k in range(4)], 1)   # [4 pixels, 4 colours]
    ind = -torch.log(freq[torch.arange(4), c]).sum(1).mean()
    print(f"independent-pixels baseline NLL {ind:.3f}   ln 256 = {math.log(256):.3f}")
    red = palette[0].repeat(4)[None]                              # solid red
    mixed = torch.cat([palette[0], palette[2], palette[0], palette[2]])[None]   # red / blue columns
    print(f"p(solid red) = {torch.exp(-nll(red)).item():.3f}   p(red/blue mix) = {torch.exp(-nll(mixed)).item():.1e}")

# ---------- sampling: one value at a time ----------
with torch.no_grad():
    s = torch.zeros(8, D, dtype=torch.long)
    for i in range(D):
        p = F.softmax(logits_all(s)[:, i], dim=-1)                # only x_<i of s is visible to row i
        s[:, i] = torch.multinomial(p, 1).squeeze(1)
    print(s.view(8, 4, 3)[:, 0].tolist())                         # first pixel of each sample
    print("all 4 pixels equal:", (s.view(8, 4, 3) == s.view(8, 4, 3)[:, :1]).all(dim=(1, 2)).tolist())
