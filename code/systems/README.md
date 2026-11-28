# Systems: large-scale training (and, later, efficient inference)

Code for the posts [大规模训练](https://chaowang15.github.io/deep-learning/large-scale-training/) and [高效推理](https://chaowang15.github.io/deep-learning/efficient-inference/). Everything runs on CPU.

| File | What it does |
|---|---|
| `memory.py` | model-state memory (16 bytes/param, ZeRO stages), activation memory (Korthikanti et al.), training-time estimate from 6ND |
| `ring_allreduce.py` | numpy simulation of ring all-reduce; checks the sum and the 2(N-1)/N traffic per worker |
| `tp_check.py` | Megatron MLP tensor parallelism (column then row split) simulated in one process; matches the full MLP |
| `kv_cache.py` | tiny causal LM: greedy decoding with and without a KV cache gives identical tokens |
| `flash_online_softmax.py` | FlashAttention's blockwise online softmax, equal to standard attention |
| `quant_int8.py` | per-channel int8 weight quantization; what one outlier does to a per-tensor scale |
| `speculative.py` | Monte Carlo check that speculative sampling reproduces the target distribution |
| `ddp_train.py` | minimal DDP loop (gloo on CPU / nccl on GPU); rank 0 checks it equals single-process large-batch training |

```bash
python3 memory.py
python3 ring_allreduce.py
python3 tp_check.py
torchrun --nproc_per_node=2 ddp_train.py     # max |DDP - single process| ~ 3e-8
python3 kv_cache.py && python3 flash_online_softmax.py && python3 quant_int8.py && python3 speculative.py
```
