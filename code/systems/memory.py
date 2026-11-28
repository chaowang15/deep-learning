"""Back-of-envelope GPU memory and time for training a decoder-only Transformer.

Model states (mixed precision + Adam), per parameter: 2 (bf16 weights) + 2 (bf16 grads)
+ 12 (fp32 master weights, Adam m, Adam v) = 16 bytes  [ZeRO paper, sec 3.1].
Activations per layer, 16-bit, no parallelism: s*b*h*(34 + 5*a*s/h) bytes
[Korthikanti et al. 2022]; the 5as/h term (attention scores) disappears with FlashAttention.
"""


def model_states_gb(params, zero_stage=0, n_gpus=1):
    p, g, o = 2 * params, 2 * params, 12 * params
    if zero_stage >= 1: o /= n_gpus
    if zero_stage >= 2: g /= n_gpus
    if zero_stage >= 3: p /= n_gpus
    return (p + g + o) / 1e9


def activations_gb(layers, seq, micro_batch, hidden, heads, flash=True):
    per_layer = seq * micro_batch * hidden * (34 + (0 if flash else 5 * heads * seq / hidden))
    return layers * per_layer / 1e9


def train_days(params, tokens, n_gpus, peak_tflops=312, mfu=0.4):
    flops = 6 * params * tokens                     # forward 2ND + backward 4ND
    return flops / (n_gpus * peak_tflops * 1e12 * mfu) / 86400


if __name__ == "__main__":
    P = 7e9                                         # a 7B model: L=32, h=4096, a=32
    print(f"model states, 1 GPU: {model_states_gb(P):.0f} GB")
    for st in (1, 2, 3):
        print(f"  ZeRO-{st} on 8 GPUs: {model_states_gb(P, st, 8):.1f} GB per GPU")
    print(f"activations s=4096 b=1: {activations_gb(32, 4096, 1, 4096, 32, flash=False):.0f} GB "
          f"(naive attention), {activations_gb(32, 4096, 1, 4096, 32):.0f} GB (FlashAttention)")
    print(f"2T tokens on 1 A100: {train_days(P, 2e12, 1) / 365:.0f} years; "
          f"on 1024 A100: {train_days(P, 2e12, 1024):.1f} days")
