"""Numerical checks for llama.py (CPU, a few seconds; needs `pip install transformers`, no download).

1. same logits as Hugging Face LlamaForCausalLM with the same (random) weights
2. greedy generation with and without the KV cache gives identical tokens
3. RoPE: the score q_m . k_n only depends on m - n
4. RMSNorm vs LayerNorm on a vector with a large mean
5. parameter counts of real configurations, and KV-cache size per token
"""
import torch
from transformers import LlamaConfig as HFConfig, LlamaForCausalLM

from llama import Llama, LlamaConfig, apply_rope, rope_cos_sin, count_params

torch.manual_seed(0)

# 1. against Hugging Face
hc = HFConfig(vocab_size=1000, hidden_size=128, intermediate_size=344, num_hidden_layers=3,
              num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=256,
              rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=False)
hf = LlamaForCausalLM(hc).eval()
ours = Llama(LlamaConfig(vocab_size=1000, max_seq_len=256, n_layer=3, n_head=8, n_kv_head=2,
                         n_embd=128, ffn_hidden=344)).eval()
sd = {k: v for k, v in hf.state_dict().items() if "rotary_emb" not in k}
print("state_dict keys identical:", set(sd) == set(ours.state_dict()))
ours.load_state_dict(sd)
idx = torch.randint(0, 1000, (2, 50))
with torch.no_grad():
    d = (ours(idx)[0] - hf(idx).logits).abs().max().item()
print(f"1. max |logit difference| vs HF LlamaForCausalLM: {d:.2e}")

# 2. KV cache
a = ours.generate(idx[:1, :10], 40, temperature=0, use_cache=False)
b = ours.generate(idx[:1, :10], 40, temperature=0, use_cache=True)
print("2. greedy tokens identical with / without KV cache:", torch.equal(a, b))

# 3. RoPE relative position
hd = 64
q, k = torch.randn(hd), torch.randn(hd)
cos, sin = rope_cos_sin(200, hd)
def score(m, n):
    qm = apply_rope(q[None, None, None], cos[m], sin[m])
    kn = apply_rope(k[None, None, None], cos[n], sin[n])
    return (qm * kn).sum().item()
print(f"3. q_m.k_n: (m,n)=(5,2) {score(5, 2):.5f}  (105,102) {score(105, 102):.5f}  (2,5) {score(2, 5):.5f}")
print(f"   norm unchanged by rotation: |q| {q.norm():.5f}  |R q| {apply_rope(q[None,None,None], cos[77], sin[77]).norm():.5f}")

# 4. RMSNorm vs LayerNorm
x = torch.tensor([[3.0, 4.0, 5.0, 6.0]])
rms = x / x.pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
ln = (x - x.mean(-1, keepdim=True)) / x.var(-1, unbiased=False, keepdim=True).add(1e-5).sqrt()
print("4. RMSNorm", [round(v, 3) for v in rms[0].tolist()], " LayerNorm", [round(v, 3) for v in ln[0].tolist()])

# 5. parameter counts (meta device: no memory)
cfgs = {
    "GPT-2 small (for scale)": None,
    "SmolLM2-135M": LlamaConfig(vocab_size=49152, max_seq_len=8192, n_layer=30, n_head=9, n_kv_head=3,
                                n_embd=576, ffn_hidden=1536, rope_theta=100000.0, tie_embeddings=True),
    "Llama 2 7B": LlamaConfig(vocab_size=32000, max_seq_len=4096, n_layer=32, n_head=32, n_kv_head=32,
                              n_embd=4096, ffn_hidden=11008),
    "Llama 3 8B": LlamaConfig(vocab_size=128256, max_seq_len=8192, n_layer=32, n_head=32, n_kv_head=8,
                              n_embd=4096, ffn_hidden=14336, rope_theta=500000.0),
}
for name, c in cfgs.items():
    if c is None:
        continue
    with torch.device("meta"):
        m = Llama(c)
    kv = 2 * c.n_layer * c.n_kv_head * (c.n_embd // c.n_head) * 2      # K and V, all layers, bf16 bytes
    print(f"5. {name}: {count_params(m):,} params; KV cache {kv / 1024:.0f} KiB per token (bf16)")
