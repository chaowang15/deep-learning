"""Megatron-style tensor parallelism for an MLP, simulated in one process with t shards.
First Linear split by columns (each shard computes part of the hidden units, GeLU is
elementwise so no communication), second Linear split by rows (each shard gives a partial
sum); one all-reduce (here: a plain sum) restores the full output."""
import torch, torch.nn.functional as F

torch.manual_seed(0); torch.set_default_dtype(torch.float64)
b, s, h, t = 2, 5, 16, 4
x = torch.randn(b, s, h)
A, B = torch.randn(h, 4 * h), torch.randn(4 * h, h)
y_full = F.gelu(x @ A) @ B

A_shards = A.chunk(t, dim=1)                 # column parallel: (h, 4h/t) each
B_shards = B.chunk(t, dim=0)                 # row parallel:    (4h/t, h) each
partials = [F.gelu(x @ A_i) @ B_i for A_i, B_i in zip(A_shards, B_shards)]
y_tp = sum(partials)                         # = all-reduce across the t GPUs
print("max |TP - full| =", (y_tp - y_full).abs().max().item())
