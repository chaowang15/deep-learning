"""GPT-2 in plain PyTorch, with the same module and parameter names as the
official checkpoint (so the Hugging Face weights load directly).

Structure (Radford et al., 2019; nanoGPT / build-nanogpt by A. Karpathy):
  wte + wpe -> L x Block(pre-LN: x + attn(ln_1(x)); x + mlp(ln_2(x))) -> ln_f -> lm_head (tied to wte)
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    block_size: int = 1024    # T_max, context length
    vocab_size: int = 50257   # 256 bytes + 50000 merges + <|endoftext|>
    n_layer: int = 12         # L
    n_head: int = 12          # h
    n_embd: int = 768         # d
    dropout: float = 0.0      # GPT-2 used 0.1; 0 for pretraining at scale, >0 on small data
    causal: bool = True       # False only for the "no mask" ablation


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # W_Q, W_K, W_V in one matrix
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)       # W_O
        self.c_proj.RESIDUAL_SCALE = True                      # see GPT._init_weights
        self.n_head, self.n_embd, self.causal = cfg.n_head, cfg.n_embd, cfg.causal
        self.dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # [B, T, C] -> [B, h, T, C/h]: every head attends independently
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # softmax(q k^T / sqrt(d_k) + M) v with the causal mask M (FlashAttention when available)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)      # concatenate the heads
        return self.resid_drop(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.gelu = nn.GELU(approximate="tanh")                # GPT-2 used the tanh approximation
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.c_proj.RESIDUAL_SCALE = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))    # pre-LN: normalize the input of the sub-layer only
        x = x + self.mlp(self.ln_2(x))     # the residual stream itself is never normalized
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),    # token embedding W_E
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),    # learned position embedding
            h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            drop=nn.Dropout(cfg.dropout),
            ln_f=nn.LayerNorm(cfg.n_embd),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight    # weight tying: one [V, d] matrix
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02
            if hasattr(m, "RESIDUAL_SCALE"):
                # each block adds 2 outputs to the residual stream; scale so its variance stays O(1)
                std *= (2 * self.cfg.n_layer) ** -0.5
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, "sequence longer than the context length"
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))   # [B, T, d] + [T, d]
        for block in self.transformer.h:
            x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))             # [B, T, V]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def configure_optimizers(self, weight_decay, lr, betas=(0.9, 0.95)):
        # decay matrices (Linear / Embedding weights); not biases or LayerNorm gains
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [{"params": decay, "weight_decay": weight_decay},
                  {"params": no_decay, "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-8)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, generator=None):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])         # crop to the context length
            logits = logits[:, -1, :] / temperature                 # last position only
            if top_k is not None:
                kth = torch.topk(logits, top_k).values[:, -1:]
                logits[logits < kth] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            if top_p is not None:
                sp, si = probs.sort(dim=-1, descending=True)
                sp[sp.cumsum(-1) - sp > top_p] = 0                  # keep the smallest set with mass >= p
                probs = torch.zeros_like(probs).scatter(-1, si, sp)
                probs = probs / probs.sum(-1, keepdim=True)
            nxt = torch.multinomial(probs, 1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

    @classmethod
    def from_pretrained(cls, name="gpt2"):
        """Load the official weights through Hugging Face transformers (needs network access)."""
        from transformers import GPT2LMHeadModel
        sizes = {"gpt2": (12, 12, 768), "gpt2-medium": (24, 16, 1024),
                 "gpt2-large": (36, 20, 1280), "gpt2-xl": (48, 25, 1600)}
        L, H, D = sizes[name]
        model = cls(GPTConfig(n_layer=L, n_head=H, n_embd=D))
        sd = model.state_dict()
        sd_hf = GPT2LMHeadModel.from_pretrained(name).state_dict()
        # OpenAI stored these as Conv1D, i.e. [in, out]; nn.Linear wants [out, in]
        transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
        for k, v in sd_hf.items():
            if k.endswith(".attn.masked_bias") or k.endswith(".attn.bias"):
                continue                                             # stored causal-mask buffers
            with torch.no_grad():
                sd[k].copy_(v.t() if k.endswith(transposed) else v)
        return model


def count_params(model, include_wpe=True):
    n = sum(p.numel() for p in model.parameters())   # tied weights are counted once
    return n if include_wpe else n - model.transformer.wpe.weight.numel()


if __name__ == "__main__":
    torch.manual_seed(0)
    m = GPT(GPTConfig())
    print("GPT-2 small parameters:", f"{count_params(m):,}")
    idx = torch.randint(0, 50257, (4, 65))
    with torch.no_grad():
        _, loss = m(idx[:, :-1], idx[:, 1:])          # inputs and targets shifted by one
        _, wrong = m(idx[:, :-1], idx[:, :-1])        # forgot to shift: target = the input token
    print(f"initial loss {loss.item():.3f} vs ln(V) = {math.log(50257):.3f}; unshifted {wrong.item():.3f}")
