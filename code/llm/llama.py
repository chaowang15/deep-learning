"""A Llama-style decoder-only Transformer in plain PyTorch, with the same parameter names as
Hugging Face's LlamaForCausalLM (so Llama / SmolLM / TinyLlama checkpoints load directly).

Changes relative to GPT-2 (gpt2.py), each one switchable for the ablation in llama_exp.py:
  norm  = "rms"    : RMSNorm instead of LayerNorm                (Zhang & Sennrich, 2019)
  pos   = "rope"   : rotary position embedding instead of a learned table   (Su et al., 2021)
  mlp   = "swiglu" : gated MLP  W_down( silu(W_gate x) * W_up x )            (Shazeer, 2020)
  n_kv_head < n_head : grouped-query attention, K/V shared by groups of heads (Ainslie et al., 2023)
  bias  = False    : no bias in any linear layer
plus a KV cache for generation.
"""
import json
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LlamaConfig:
    vocab_size: int = 32000
    max_seq_len: int = 2048        # only sizes the KV cache / the learned table; RoPE itself has no limit
    n_layer: int = 12              # L
    n_head: int = 12               # h, query heads
    n_kv_head: int = 12            # h_kv, key/value heads (= h: MHA, 1: MQA, in between: GQA)
    n_embd: int = 768              # d
    ffn_hidden: int = 2048         # hidden width of the MLP (Llama: about 8d/3, rounded)
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_embeddings: bool = False
    dropout: float = 0.0
    # ablation switches (Llama defaults)
    norm: str = "rms"              # "rms" | "layer"
    pos: str = "rope"              # "rope" | "learned"
    mlp: str = "swiglu"            # "swiglu" | "gelu"
    bias: bool = False


# ---------------------------------------------------------------- RMSNorm
class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * g      (no mean subtraction, no bias)"""

    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()                                                  # compute the statistic in fp32
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def make_norm(cfg):
    if cfg.norm == "rms":
        return RMSNorm(cfg.n_embd, cfg.norm_eps)
    return nn.LayerNorm(cfg.n_embd, eps=cfg.norm_eps, bias=cfg.bias)


# ---------------------------------------------------------------- RoPE
def rope_cos_sin(T, head_dim, theta=10000.0, start=0, device=None):
    """cos, sin of shape [T, head_dim] for positions start..start+T-1.

    Pair i of every head rotates by angle m * theta^(-2i/head_dim). The "rotate_half" layout used
    by Hugging Face pairs dimension i with dimension i + head_dim/2.
    """
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)   # [hd/2]
    pos = torch.arange(start, start + T, device=device).float()
    ang = torch.outer(pos, inv_freq)                                   # [T, hd/2], angle = m * omega_i
    ang = torch.cat([ang, ang], dim=-1)                                # [T, hd]
    return ang.cos(), ang.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    """x: [B, h, T, hd]. Rotates each pair (x_i, x_{i+hd/2}) by its angle: R(m * omega_i) [x_i, x_{i+hd/2}]."""
    return x * cos + rotate_half(x) * sin


# ---------------------------------------------------------------- attention with GQA and KV cache
class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0 and cfg.n_head % cfg.n_kv_head == 0
        self.h, self.h_kv = cfg.n_head, cfg.n_kv_head
        self.hd = cfg.n_embd // cfg.n_head
        self.q_proj = nn.Linear(cfg.n_embd, self.h * self.hd, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.n_embd, self.h_kv * self.hd, bias=cfg.bias)   # fewer K/V heads
        self.v_proj = nn.Linear(cfg.n_embd, self.h_kv * self.hd, bias=cfg.bias)
        self.o_proj = nn.Linear(self.h * self.hd, cfg.n_embd, bias=cfg.bias)
        self.o_proj.RESIDUAL_SCALE = True
        self.use_rope, self.dropout = cfg.pos == "rope", cfg.dropout
        self.cache_k = self.cache_v = None

    def forward(self, x, cos, sin, start_pos=0, use_cache=False):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.h, self.hd).transpose(1, 2)        # [B, h,    T, hd]
        k = self.k_proj(x).view(B, T, self.h_kv, self.hd).transpose(1, 2)     # [B, h_kv, T, hd]
        v = self.v_proj(x).view(B, T, self.h_kv, self.hd).transpose(1, 2)
        if self.use_rope:                                   # rotate q and k (never v) by their positions
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if use_cache:                                       # append the new K/V, attend over everything so far
            if start_pos == 0:
                self.cache_k, self.cache_v = k, v
            else:
                self.cache_k = torch.cat([self.cache_k, k], dim=2)
                self.cache_v = torch.cat([self.cache_v, v], dim=2)
            k, v = self.cache_k, self.cache_v
        S = k.shape[2]                                      # number of keys = start_pos + T
        rep = self.h // self.h_kv                           # each K/V head serves `rep` query heads
        k = k.repeat_interleave(rep, dim=1)                 # [B, h, S, hd]
        v = v.repeat_interleave(rep, dim=1)
        if T == S:                                          # training / prefill: plain causal mask
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.dropout if self.training else 0.0)
        else:                                               # decoding: query t sits at position S-T+t
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).contiguous().view(B, T, self.h * self.hd)
        return self.o_proj(y)


# ---------------------------------------------------------------- MLP
class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.kind = cfg.mlp
        if cfg.mlp == "swiglu":
            self.gate_proj = nn.Linear(cfg.n_embd, cfg.ffn_hidden, bias=cfg.bias)
        self.up_proj = nn.Linear(cfg.n_embd, cfg.ffn_hidden, bias=cfg.bias)
        self.down_proj = nn.Linear(cfg.ffn_hidden, cfg.n_embd, bias=cfg.bias)
        self.down_proj.RESIDUAL_SCALE = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        if self.kind == "swiglu":
            h = F.silu(self.gate_proj(x)) * self.up_proj(x)       # gate (0..1-ish) times a linear "value"
        else:
            h = F.gelu(self.up_proj(x), approximate="tanh")       # GPT-2's MLP
        return self.drop(self.down_proj(h))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = make_norm(cfg)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = make_norm(cfg)
        self.mlp = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, start_pos=0, use_cache=False):
        x = x + self.drop(self.self_attn(self.input_layernorm(x), cos, sin, start_pos, use_cache))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Llama(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        mods = dict(embed_tokens=nn.Embedding(cfg.vocab_size, cfg.n_embd),
                    layers=nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer)),
                    norm=make_norm(cfg))
        if cfg.pos == "learned":
            mods["embed_positions"] = nn.Embedding(cfg.max_seq_len, cfg.n_embd)
        self.model = nn.ModuleDict(mods)
        self.drop = nn.Dropout(cfg.dropout)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.apply(self._init_weights)

    def _init_weights(self, m):                  # same scheme as gpt2.py, so the ablation only changes structure
        if isinstance(m, nn.Linear):
            std = 0.02 * ((2 * self.cfg.n_layer) ** -0.5 if hasattr(m, "RESIDUAL_SCALE") else 1)
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, start_pos=0, use_cache=False):
        B, T = idx.shape
        x = self.model.embed_tokens(idx)
        hd = self.cfg.n_embd // self.cfg.n_head
        cos, sin = rope_cos_sin(T, hd, self.cfg.rope_theta, start_pos, idx.device)
        if self.cfg.pos == "learned":
            x = x + self.model.embed_positions(torch.arange(start_pos, start_pos + T, device=idx.device))
        x = self.drop(x)
        for layer in self.model.layers:
            x = layer(x, cos, sin, start_pos, use_cache)
        logits = self.lm_head(self.model.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def configure_optimizers(self, weight_decay, lr, betas=(0.9, 0.95)):
        params = [p for p in self.parameters() if p.requires_grad]
        groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
                  {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-8)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, use_cache=True, generator=None):
        """With use_cache, the prompt is processed once (prefill) and every later step feeds one token."""
        out, start, cur = idx, 0, idx
        for _ in range(max_new_tokens):
            if use_cache:
                logits, _ = self(cur, start_pos=start, use_cache=True)
                start += cur.shape[1]
            else:
                logits, _ = self(out[:, -self.cfg.max_seq_len:])
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                kth = torch.topk(logits, top_k).values[:, -1:]
                logits[logits < kth] = -float("inf")
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=generator)
            out = torch.cat([out, nxt], dim=1)
            cur = nxt
        return out

    @classmethod
    def from_pretrained(cls, name):
        """Load a Hugging Face Llama-architecture checkpoint (e.g. HuggingFaceTB/SmolLM2-135M)."""
        from transformers import AutoConfig, AutoModelForCausalLM
        hc = AutoConfig.from_pretrained(name)
        cfg = LlamaConfig(vocab_size=hc.vocab_size, max_seq_len=hc.max_position_embeddings,
                          n_layer=hc.num_hidden_layers, n_head=hc.num_attention_heads,
                          n_kv_head=hc.num_key_value_heads, n_embd=hc.hidden_size,
                          ffn_hidden=hc.intermediate_size, norm_eps=hc.rms_norm_eps,
                          rope_theta=hc.rope_theta, tie_embeddings=hc.tie_word_embeddings)
        model = cls(cfg)
        sd = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).state_dict()
        sd = {k: v for k, v in sd.items() if "rotary_emb" not in k}     # HF caches inv_freq as a buffer
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
        return model


def count_params(model):
    return sum(p.numel() for p in model.parameters())           # shared tensors are counted once


def config_json(cfg):
    return json.dumps(asdict(cfg))
