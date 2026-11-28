# Systems: large-scale training (and, later, efficient inference)

Code for the post [大规模训练：从单卡到多机多卡](https://chaowang15.github.io/deep-learning/large-scale-training/). Everything runs on CPU.

| File | What it does |
|---|---|
| `memory.py` | model-state memory (16 bytes/param, ZeRO stages), activation memory (Korthikanti et al.), training-time estimate from 6ND |
| `ring_allreduce.py` | numpy simulation of ring all-reduce; checks the sum and the 2(N-1)/N traffic per worker |
| `tp_check.py` | Megatron MLP tensor parallelism (column then row split) simulated in one process; matches the full MLP |
| `ddp_train.py` | minimal DDP loop (gloo on CPU / nccl on GPU); rank 0 checks it equals single-process large-batch training |

```bash
python3 memory.py
python3 ring_allreduce.py
python3 tp_check.py
torchrun --nproc_per_node=2 ddp_train.py     # max |DDP - single process| ~ 3e-8
```
