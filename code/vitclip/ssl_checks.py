"""Small CPU checks for the self-supervised section (MAE masking, DINO loss,
centering / sharpening collapse diagnostics, KoLeo)."""
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)


# ---------------- MAE: random masking as in the official implementation ----------------
def random_masking(x, mask_ratio=0.75):
    B, N, D = x.shape
    n_keep = int(N * (1 - mask_ratio))
    noise = torch.rand(B, N)                              # one random score per patch
    ids_shuffle = torch.argsort(noise, dim=1)             # small score = keep
    ids_restore = torch.argsort(ids_shuffle, dim=1)       # inverse permutation
    ids_keep = ids_shuffle[:, :n_keep]
    x_vis = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
    mask = torch.ones(B, N)
    mask[:, :n_keep] = 0                                  # 0 = visible, 1 = masked
    mask = torch.gather(mask, 1, ids_restore)             # back to original patch order
    return x_vis, mask, ids_restore


def mae_check():
    B, N, D = 2, 196, 768
    x = torch.randn(B, N, D)
    x_vis, mask, ids_restore = random_masking(x)
    print("x_vis", tuple(x_vis.shape), "mask", tuple(mask.shape),
          "masked per image", mask.sum(1).tolist())

    # decoder side: append mask tokens, then un-shuffle with ids_restore
    mask_token = torch.zeros(1, 1, D)
    y = torch.cat([x_vis, mask_token.expand(B, N - x_vis.shape[1], -1)], dim=1)
    y = torch.gather(y, 1, ids_restore.unsqueeze(-1).expand(-1, -1, D))
    vis = mask == 0
    assert torch.equal(y[vis], x[vis])                    # visible tokens back in place
    assert (y[~vis] == 0).all()                           # masked slots hold the mask token

    # loss on normalized pixels, masked patches only
    p, C = 16, 3
    target = torch.randn(B, N, p * p * C)
    mu, var = target.mean(-1, keepdim=True), target.var(-1, keepdim=True)
    target = (target - mu) / (var + 1e-6) ** 0.5
    pred = torch.randn(B, N, p * p * C)
    loss = ((pred - target) ** 2).mean(-1)                # (B, N) per-patch MSE
    loss = (loss * mask).sum() / mask.sum()
    print("MAE loss on random prediction:", round(loss.item(), 3))
    enc_tokens = x_vis.shape[1]
    print(f"encoder tokens {enc_tokens} / {N} -> linear layers x{N / enc_tokens:.1f} cheaper, "
          f"attention x{(N / enc_tokens) ** 2:.1f} cheaper")


# ---------------- DINO loss with centering ----------------
class DINOLoss:
    def __init__(self, K, tau_s=0.1, tau_t=0.04, m=0.9):
        self.center = torch.zeros(1, K)
        self.tau_s, self.tau_t, self.m = tau_s, tau_t, m

    def __call__(self, s_out, t_out, n_crops):
        # s_out: (n_crops*B, K), t_out: (2*B, K); the first 2 crops are global
        s = (s_out / self.tau_s).chunk(n_crops)
        t = F.softmax((t_out - self.center) / self.tau_t, dim=-1).detach().chunk(2)
        total, n = 0.0, 0
        for i, q in enumerate(t):
            for v, sv in enumerate(s):
                if v == i:                                # same view: skip
                    continue
                total += torch.sum(-q * F.log_softmax(sv, dim=-1), dim=-1).mean()
                n += 1
        self.update_center(t_out)
        return total / n

    @torch.no_grad()
    def update_center(self, t_out):
        self.center = self.m * self.center + (1 - self.m) * t_out.mean(0, keepdim=True)


def entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


def dino_check():
    torch.manual_seed(0)
    B, K, n_crops = 8, 4096, 2 + 6
    loss_fn = DINOLoss(K)
    s_out = 0.01 * torch.randn(n_crops * B, K)            # near-uniform student at init
    t_out = torch.randn(2 * B, K)
    loss = loss_fn(s_out, t_out, n_crops)
    print(f"DINO loss {loss.item():.3f}  (log K = {math.log(K):.3f}),"
          f" terms = {2 * (n_crops - 1)}, center {tuple(loss_fn.center.shape)}")
    assert loss.dim() == 0 and loss_fn.center.shape == (1, K)
    assert abs(loss.item() - math.log(K)) < 0.05           # uniform student -> loss = log K

    # collapse diagnostics: teacher logits dominated by one dimension
    B, K = 256, 1024
    g = 0.5 * torch.randn(B, K)
    g[:, 0] += 5.0                                         # the "collapsing" dimension
    c = g.mean(0, keepdim=True)                            # converged center
    print(f"{'setting':22s} {'H(P) per sample':>16s} {'H(mean P)':>10s} {'#argmax':>8s}"
          f"   (log K = {math.log(K):.2f})")
    for name, logits, tau in [("sharpen only", g, 0.04),
                              ("center only", g - c, 1.0),
                              ("center + sharpen", g - c, 0.04)]:
        P = F.softmax(logits / tau, dim=-1)
        print(f"{name:22s} {entropy(P).mean().item():16.2f} {entropy(P.mean(0)).item():10.2f}"
              f" {P.argmax(-1).unique().numel():8d}")


# ---------------- KoLeo regularizer ----------------
def koleo(x, eps=1e-8):
    x = F.normalize(x, dim=-1)
    d = torch.cdist(x, x)
    d.fill_diagonal_(float("inf"))
    return -torch.log(d.min(dim=1).values + eps).mean()


def koleo_check():
    spread = torch.randn(256, 64)
    clumped = torch.randn(1, 64) + 0.05 * torch.randn(256, 64)
    print(f"KoLeo spread {koleo(spread).item():.2f}, clumped {koleo(clumped).item():.2f}")


if __name__ == "__main__":
    mae_check()
    dino_check()
    koleo_check()
