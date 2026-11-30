"""LLaVA-style multimodal LLM in miniature:
   frozen CLIP-ViT patch features -> projector -> visual tokens -> (small) Llama.

Reuses the CLIP of code/vitclip and the Llama of code/llm.
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "vitclip"))
sys.path.insert(0, os.path.join(HERE, "..", "llm"))
from clip import CLIP, ImageEncoder, TextEncoder  # noqa: E402
from llama import Llama, LlamaConfig, rope_cos_sin  # noqa: E402

import shapes  # noqa: E402

V_DIM = 96            # ViT width
D = 128               # LLM width


def make_clip():
    img = ImageEncoder(img=32, patch=8, in_ch=3, dim=V_DIM, depth=4, heads=4, embed=64)   # 4x4 = 16 patches
    txt = TextEncoder(vocab=shapes.VOCAB, ctx=40, dim=96, depth=3, heads=4, embed=64)
    return CLIP(img, txt)


def patch_features(enc: ImageEncoder, img, layer=-2):
    """Grid features as LLaVA uses them: the patch tokens (no [CLS]) of the
    penultimate Transformer layer, before ln_post / proj.  (B, 16, V_DIM)"""
    x = enc.patch_embed(img).flatten(2).transpose(1, 2)
    x = torch.cat([enc.cls.expand(len(x), 1, -1), x], 1) + enc.pos
    x = enc.ln_pre(x)
    blocks = enc.tower.blocks
    for b in blocks[:len(blocks) + 1 + layer]:          # layer=-2: skip the last block
        x = b(x)
    return x[:, 1:]


def make_llm():
    cfg = LlamaConfig(vocab_size=shapes.VOCAB, max_seq_len=64, n_layer=4, n_head=4, n_kv_head=4,
                      n_embd=D, ffn_hidden=352, tie_embeddings=True)
    return Llama(cfg)


# ------------------------------------------------------------------ projectors
class Linear(nn.Module):                                # LLaVA (v1): one matrix W
    n_out = 16

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(V_DIM, D)

    def forward(self, f):                               # (B, 16, V_DIM) -> (B, 16, D)
        return self.proj(f)


class MLP(nn.Module):                                   # LLaVA-1.5: Linear -> GELU -> Linear
    n_out = 16

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(V_DIM, D), nn.GELU(), nn.Linear(D, D))

    def forward(self, f):
        return self.net(f)


class Pool(nn.Module):                                  # average all patches into ONE visual token
    n_out = 1

    def __init__(self):
        super().__init__()
        self.net = MLP()

    def forward(self, f):
        return self.net(f.mean(1, keepdim=True))


class Resampler(nn.Module):
    """Q-Former / Perceiver-Resampler style: K learned queries cross-attend to the
    patch features, so the LLM always sees K visual tokens however many patches there are."""

    def __init__(self, k=4, layers=2, heads=4):
        super().__init__()
        self.n_out = k
        self.queries = nn.Parameter(torch.randn(k, D) * 0.02)
        self.kv = nn.Linear(V_DIM, D)
        self.attn = nn.ModuleList(nn.MultiheadAttention(D, heads, batch_first=True) for _ in range(layers))
        self.ln_q = nn.ModuleList(nn.LayerNorm(D) for _ in range(layers))
        self.ff = nn.ModuleList(nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
                                for _ in range(layers))
        self.out = nn.Linear(D, D)

    def forward(self, f):
        kv = self.kv(f)                                 # (B, 16, D)
        q = self.queries.expand(len(f), -1, -1)         # (B, K, D)
        for attn, ln, ff in zip(self.attn, self.ln_q, self.ff):
            q = q + attn(ln(q), kv, kv, need_weights=False)[0]   # queries read the image
            q = q + ff(q)
        return self.out(q)


PROJECTORS = {"linear": Linear, "mlp": MLP, "pool": Pool, "resampler": Resampler}


# ------------------------------------------------------------------ the multimodal model
class MLLM(nn.Module):
    def __init__(self, vision: ImageEncoder, llm: Llama, projector: nn.Module):
        super().__init__()
        self.vision, self.llm, self.projector = vision, llm, projector
        self.n_img = projector.n_out

    def embed(self, img, ids):
        """Token embeddings with the first n_img slots replaced by visual tokens."""
        x = self.llm.model.embed_tokens(ids)            # (B, T, D); slots hold the <img> placeholder
        if self.n_img:
            with torch.no_grad():                       # the vision encoder is always frozen
                f = patch_features(self.vision, img)
            v = self.projector(f)                       # (B, n_img, D)
            if img is not None and getattr(self, "blind", False):
                v = torch.zeros_like(v)                 # ablation: the LLM gets no image information
            x = torch.cat([v, x[:, self.n_img:]], 1)
        return x

    def forward(self, img, ids, targets=None):
        x = self.embed(img, ids)
        hd = D // self.llm.cfg.n_head
        cos, sin = rope_cos_sin(x.shape[1], hd, self.llm.cfg.rope_theta, 0, x.device)
        for layer in self.llm.model.layers:
            x = layer(x, cos, sin)
        logits = self.llm.lm_head(self.llm.model.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def answer(self, img, prompts, max_new=24):
        """Greedy decoding; prompts of different lengths are handled one length-group at a time."""
        self.eval()
        out = [None] * len(prompts)
        by_len = {}
        for i, p in enumerate(prompts):
            by_len.setdefault(len(p), []).append(i)
        for L, idx in by_len.items():
            ids = torch.tensor([[shapes.IMG] * self.n_img + prompts[i] for i in idx])
            im = img[idx] if img is not None else None
            done = [None] * len(idx)
            for _ in range(max_new):
                logits, _ = self(im, ids)
                nxt = logits[:, -1].argmax(-1)
                ids = torch.cat([ids, nxt[:, None]], 1)
                for j, t in enumerate(nxt.tolist()):
                    if done[j] is None and t == shapes.EOS:
                        done[j] = ids.shape[1] - 1
                if all(d is not None for d in done):
                    break
            start = self.n_img + L
            for j, i in enumerate(idx):
                end = done[j] if done[j] is not None else ids.shape[1]
                out[i] = shapes.decode(ids[j, start:end].tolist())
        self.train()
        return out
