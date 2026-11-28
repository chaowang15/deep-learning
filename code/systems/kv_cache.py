"""Greedy decoding with and without a KV cache on a tiny random causal Transformer:
same tokens, but the cached version only runs the new token through the model."""
import time
import torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(0)
V, D, H, L = 100, 64, 4, 2


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.o = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x, cache=None):              # x: (B, T_new, D)
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        if cache is not None:                      # append new K, V to the cache
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2); v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        S = k.shape[2]                             # total length so far
        # causal mask: new query i (absolute position S-T+i) sees keys 0..S-T+i
        mask = torch.ones(T, S, dtype=torch.bool).tril(S - T)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, D), nn.Embedding(512, D)
        self.layers = nn.ModuleList(Layer() for _ in range(L))
        self.head = nn.Linear(D, V)

    def forward(self, ids, caches=None, start=0):
        x = self.emb(ids) + self.pos(torch.arange(start, start + ids.shape[1]))
        for i, layer in enumerate(self.layers):
            x = layer(x, None if caches is None else caches[i])
        return self.head(x)


@torch.no_grad()
def generate_no_cache(m, prompt, n):
    ids = prompt
    for _ in range(n):                             # recompute the whole sequence every step
        nxt = m(ids)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
    return ids


@torch.no_grad()
def generate_cache(m, prompt, n):
    caches = [dict() for _ in range(L)]
    logits = m(prompt, caches)                     # prefill: whole prompt at once
    ids = prompt
    for _ in range(n):                             # decode: one token per step
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
        logits = m(nxt, caches, start=ids.shape[1] - 1)
    return ids


if __name__ == "__main__":
    m = TinyLM().eval()
    prompt = torch.randint(0, V, (2, 10))
    t0 = time.time(); a = generate_no_cache(m, prompt, 200); t1 = time.time()
    b = generate_cache(m, prompt, 200); t2 = time.time()
    print("same tokens:", torch.equal(a, b), f"| no cache {t1 - t0:.2f}s, with cache {t2 - t1:.2f}s")
