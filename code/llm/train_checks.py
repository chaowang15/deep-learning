"""Small numerical checks behind the training section of the GPT-2 post (CPU, a few seconds).

1. gradient accumulation: k micro-batches with loss / k give the same gradient as one big batch
2. bf16 autocast: how far the loss moves from fp32 (CPU autocast here; on GPU it is the same idea)
"""
import torch

from gpt2 import GPT, GPTConfig

torch.manual_seed(0)
cfg = GPTConfig(block_size=64, vocab_size=1024, n_layer=2, n_head=4, n_embd=128)
model = GPT(cfg)
x = torch.randint(0, 1024, (8, 65))
inp, tgt = x[:, :-1], x[:, 1:]


def grads():
    return torch.cat([p.grad.flatten() for p in model.parameters()])


# 1. one batch of 8
model.zero_grad(); model(inp, tgt)[1].backward(); g_big = grads()
# 4 micro-batches of 2, loss divided by 4
model.zero_grad()
for i in range(4):
    (model(inp[2 * i:2 * i + 2], tgt[2 * i:2 * i + 2])[1] / 4).backward()
g_acc = grads()
# 4 micro-batches of 2, forgot to divide
model.zero_grad()
for i in range(4):
    model(inp[2 * i:2 * i + 2], tgt[2 * i:2 * i + 2])[1].backward()
g_bad = grads()
print(f"accumulated / 4 vs big batch: max abs diff {(g_acc - g_big).abs().max():.2e}")
print(f"forgot / 4: gradient norm ratio {g_bad.norm() / g_big.norm():.3f}")

# 2. bf16 autocast
with torch.no_grad():
    l32 = model(inp, tgt)[1].item()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        l16 = model(inp, tgt)[1].item()
print(f"loss fp32 {l32:.4f}, bf16 autocast {l16:.4f}")
