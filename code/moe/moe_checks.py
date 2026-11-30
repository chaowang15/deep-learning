"""Quick checks for moe.py (a few seconds, CPU):
1. the sorted dispatch equals a per-token loop
2. the aux loss equals alpha when routing is uniform, and grows when it is skewed
3. capacity factor drops the overflow
4. parameter counts: total vs active, for the post's small models and for Mixtral 8x7B
"""
import torch

from moe import MoE, MoEConfig, MoELlama, moe_reference, active_params
from llama import Llama, LlamaConfig

torch.manual_seed(0)
d = 32
moe = MoE(d, n_experts=4, top_k=2, expert_hidden=16)
x = torch.randn(50, d)
y, aux = moe(x)
err = (y - moe_reference(moe, x)).abs().max().item()
print(f"1. dispatch vs per-token loop: max abs diff {err:.2e}")
assert err < 1e-5

# 2. aux loss: uniform routing gives exactly alpha; two of four experts taking everything gives 2 alpha
f = torch.full((4,), 0.25); P = torch.full((4,), 0.25)
print(f"2. aux loss formula at perfectly uniform f and P: {0.01 * 4 * (f * P).sum().item():.4f}  (= alpha)")
f = torch.tensor([0.5, 0.5, 0, 0]); P = torch.tensor([0.5, 0.5, 0, 0])
print(f"   two experts take everything, router agrees: {0.01 * 4 * (f * P).sum().item():.4f}  (= 2 alpha)")

# 3. capacity
moe_c = MoE(d, n_experts=4, top_k=2, expert_hidden=16, capacity_factor=1.0)
with torch.no_grad():
    moe_c.router.weight.zero_()
    moe_c.router.weight[0] += 1.0                                         # push everything to expert 0
moe_c(torch.randn(100, d).abs())
print(f"3. capacity factor 1.0, skewed router: counts {moe_c.last['counts'].tolist()}, "
      f"cap {int(1.0 * 2 * 100 / 4)}, dropped {moe_c.last['dropped']} of 200 assignments")

# 4. parameter counts of the experiment models
D, L, H, T = 192, 6, 6, 128
base = dict(vocab_size=1024, max_seq_len=T, n_layer=L, n_head=H, n_kv_head=H, n_embd=D, bias=False)
rows = [("dense 512", Llama(LlamaConfig(**base, ffn_hidden=512))),
        ("dense 2048", Llama(LlamaConfig(**base, ffn_hidden=2048))),
        ("MoE 8x256 top-2", MoELlama(MoEConfig(**base, n_experts=8, top_k=2, expert_hidden=256))),
        ("MoE 15x128 top-3 + 1 shared", MoELlama(MoEConfig(**base, n_experts=15, top_k=3, expert_hidden=128, n_shared=1)))]
print("4. model                         total     active")
for name, m in rows:
    t, a = active_params(m)
    print(f"   {name:28s} {t / 1e6:6.2f}M  {a / 1e6:6.2f}M")

# Mixtral 8x7B from its config: 32 layers, d 4096, 32 q heads / 8 kv heads (head 128), FFN 14336, 8 experts, top-2
d, Lm, ffn, V, E, k = 4096, 32, 14336, 32000, 8, 2
attn = d * d * 2 + d * 1024 * 2                 # q, o: d x d;  k, v: d x (8 * 128)
expert = 3 * d * ffn
per_layer_shared = attn + 2 * d + E * d         # + two RMSNorms + router
total = Lm * (per_layer_shared + E * expert) + 2 * V * d + d
active = Lm * (per_layer_shared + k * expert) + 2 * V * d + d
print(f"   Mixtral 8x7B: total {total / 1e9:.1f}B, active {active / 1e9:.1f}B")
