"""Mixture-of-Experts (MoE) FFN layer and a Llama with MoE layers, in plain PyTorch.

    router   : s = x W_r                       (one logit per expert)
    top-k    : keep the k largest logits per token
    gates    : g = softmax over the kept k logits   (Mixtral style; renormalized)
    output   : y = sum_{i in topk} g_i * E_i(x)  (+ shared experts, DeepSeekMoE)

Load balancing (`balance`):
    "none" : nothing
    "aux"  : Switch Transformer auxiliary loss  L_aux = alpha * N * sum_i f_i * P_i
    "bias" : DeepSeek-V3 auxiliary-loss-free balancing: a per-expert bias b_i is added to the
             logits only for choosing the top-k (not for the gate values), and after every step
             b_i += gamma * sign(mean load - load_i)
Optional router z-loss (ST-MoE): beta * mean(logsumexp(s)^2).
Optional capacity factor: each expert takes at most C = cf * k * N_tokens / N_experts tokens,
the rest of its assignments are dropped (the token keeps only the residual path for that slot).
"""
import os
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llm"))
from llama import Llama, LlamaConfig, Block  # noqa: E402


class Expert(nn.Module):
    """One SwiGLU FFN: W_down( silu(W_gate x) * W_up x )."""

    def __init__(self, d, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(d, hidden, bias=False)
        self.up_proj = nn.Linear(d, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d, bias=False)
        self.down_proj.RESIDUAL_SCALE = True

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    def __init__(self, d, n_experts=8, top_k=2, expert_hidden=256, n_shared=0,
                 balance="aux", aux_alpha=0.01, z_beta=0.0, bias_gamma=1e-3, capacity_factor=None):
        super().__init__()
        self.E, self.k = n_experts, top_k
        self.balance, self.aux_alpha, self.z_beta, self.gamma = balance, aux_alpha, z_beta, bias_gamma
        self.cf = capacity_factor
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList(Expert(d, expert_hidden) for _ in range(n_experts))
        self.shared = Expert(d, n_shared * expert_hidden) if n_shared else None
        self.register_buffer("bias", torch.zeros(n_experts))      # only used by balance="bias"
        self.last = {}                                             # stats of the last forward pass

    def route(self, x):
        """x: [N, d] -> topk expert ids [N, k], gate values [N, k], router logits [N, E]."""
        logits = self.router(x)                                          # s, [N, E]
        choose = logits + self.bias if self.balance == "bias" else logits
        idx = choose.topk(self.k, dim=-1).indices                        # selection may use the bias ...
        gates = F.softmax(logits.gather(-1, idx), dim=-1)                # ... gate values never do
        return idx, gates, logits

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])                                     # [N, d], N = B*T tokens
        N = x.shape[0]
        idx, gates, logits = self.route(x)

        # ---- dispatch: sort the N*k (token, slot) assignments by expert
        flat_e = idx.reshape(-1)                                         # [N*k]
        flat_tok = torch.arange(N, device=x.device).repeat_interleave(self.k)
        flat_g = gates.reshape(-1)
        order = flat_e.argsort(stable=True)
        flat_e, flat_tok, flat_g = flat_e[order], flat_tok[order], flat_g[order]
        counts = torch.bincount(flat_e, minlength=self.E)                # tokens per expert (before dropping)

        keep = torch.ones_like(flat_g, dtype=torch.bool)
        if self.cf is not None:                                          # capacity: first C per expert survive
            cap = int(self.cf * self.k * N / self.E)
            start = torch.cumsum(counts, 0) - counts
            rank = torch.arange(len(flat_e), device=x.device) - start[flat_e]
            keep = rank < cap

        y = torch.zeros_like(x)
        offs = [0] + torch.cumsum(counts, 0).tolist()
        for e in range(self.E):
            a, b = offs[e], offs[e + 1]
            if a == b:
                continue
            sel = keep[a:b]
            tok, g = flat_tok[a:b][sel], flat_g[a:b][sel]
            if len(tok):
                y.index_add_(0, tok, g[:, None] * self.experts[e](x[tok]))  # scatter back, weighted
        if self.shared is not None:
            y = y + self.shared(x)

        # ---- losses and stats
        frac = counts.float() / (N * self.k)                             # f_i: share of assignments
        aux = x.new_zeros(())
        if self.balance == "aux":
            P = F.softmax(logits, dim=-1).mean(0)                        # P_i: mean router probability
            aux = self.aux_alpha * self.E * (frac.detach() * P).sum()
        if self.z_beta:
            aux = aux + self.z_beta * torch.logsumexp(logits, -1).pow(2).mean()
        if self.balance == "bias" and self.training:
            with torch.no_grad():
                self.bias += self.gamma * torch.sign(counts.float().mean() - counts.float())
        self.last = dict(counts=counts.detach(), dropped=int((~keep).sum()), aux=aux)
        return y.reshape(shape), aux


def moe_reference(moe, x):
    """Slow per-token loop, for checking the dispatched implementation (no capacity, no shared)."""
    x = x.reshape(-1, x.shape[-1])
    idx, gates, _ = moe.route(x)
    out = []
    for n in range(x.shape[0]):
        out.append(sum(gates[n, j] * moe.experts[int(idx[n, j])](x[n]) for j in range(moe.k)))
    return torch.stack(out)


@dataclass
class MoEConfig(LlamaConfig):
    n_experts: int = 8
    top_k: int = 2
    expert_hidden: int = 256
    n_shared: int = 0
    balance: str = "aux"
    aux_alpha: float = 0.01
    z_beta: float = 0.0
    bias_gamma: float = 1e-3
    capacity_factor: float = None


class MoEBlock(Block):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.mlp = MoE(cfg.n_embd, cfg.n_experts, cfg.top_k, cfg.expert_hidden, cfg.n_shared,
                       cfg.balance, cfg.aux_alpha, cfg.z_beta, cfg.bias_gamma, cfg.capacity_factor)

    def forward(self, x, cos, sin, start_pos=0, use_cache=False):
        x = x + self.drop(self.self_attn(self.input_layernorm(x), cos, sin, start_pos, use_cache))
        h, aux = self.mlp(self.post_attention_layernorm(x))
        self.aux = aux
        return x + h


class MoELlama(Llama):
    """Llama whose every FFN is an MoE layer. forward returns (logits, lm_loss); aux loss via .aux_loss()."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.model.layers = nn.ModuleList(MoEBlock(cfg) for _ in range(cfg.n_layer))
        self.apply(self._init_weights)

    def aux_loss(self):
        return sum(l.aux for l in self.model.layers)

    def moe_layers(self):
        return [l.mlp for l in self.model.layers]


def active_params(model):
    """Parameters touched per token: everything except the (E - k) unused routed experts per layer."""
    total = sum(p.numel() for p in model.parameters())
    if not isinstance(model, MoELlama):
        return total, total
    unused = 0
    for m in model.moe_layers():
        per = sum(p.numel() for p in m.experts[0].parameters())
        unused += (m.E - m.k) * per
    return total, total - unused
