"""The core of FlashAttention: attention computed block by block over K/V with an
online softmax (running max m, running denominator l), never forming the full
N x N score matrix. Matches standard attention up to float rounding."""
import torch

torch.manual_seed(0)
N, d, Bc = 256, 64, 32                    # sequence length, head dim, K/V block size
q, k, v = torch.randn(N, d), torch.randn(N, d), torch.randn(N, d)

ref = torch.softmax(q @ k.T / d ** 0.5, dim=-1) @ v        # standard: materializes N x N

o = torch.zeros(N, d)                     # running (unnormalized) output
m = torch.full((N, 1), -float("inf"))     # running row max
l = torch.zeros(N, 1)                     # running softmax denominator
for j in range(0, N, Bc):                 # one K/V block at a time (on GPU: loaded into SRAM)
    s = q @ k[j:j + Bc].T / d ** 0.5      # (N, Bc) scores for this block only
    m_new = torch.maximum(m, s.max(-1, keepdim=True).values)
    p = torch.exp(s - m_new)
    scale = torch.exp(m - m_new)          # rescale what was accumulated with the old max
    l = l * scale + p.sum(-1, keepdim=True)
    o = o * scale + p @ v[j:j + Bc]
    m = m_new
out = o / l
print("max |flash - standard| =", (out - ref).abs().max().item())
