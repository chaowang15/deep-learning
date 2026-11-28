"""Weight-only int8 quantization of a Linear layer: symmetric, one scale per output
channel. Weights take 1 byte instead of 2 (bf16); outputs change very little."""
import torch

torch.manual_seed(0)
W = torch.randn(4096, 4096) * 0.02        # (out, in) like nn.Linear.weight
x = torch.randn(8, 4096)

scale = W.abs().amax(dim=1, keepdim=True) / 127          # per output channel
W_q = torch.clamp(torch.round(W / scale), -127, 127).to(torch.int8)
W_dq = W_q.float() * scale                                # dequantize (done on the fly in a kernel)

y, y_q = x @ W.T, x @ W_dq.T
rel = ((y_q - y).norm() / y.norm()).item()
print(f"int8 weight bytes: {W_q.numel() / 2**20:.0f} MiB (bf16: {2 * W.numel() / 2**20:.0f} MiB), "
      f"relative output error {rel:.4f}")

# per-tensor scale with one outlier weight: the scale blows up and the error grows
W2 = W.clone(); W2[0, 0] = 5.0
s2 = W2.abs().max() / 127
y2 = x @ (torch.round(W2 / s2).clamp(-127, 127) * s2).T
print(f"per-tensor scale with one outlier: relative error {((y2 - x @ W2.T).norm() / (x @ W2.T).norm()).item():.4f}")
