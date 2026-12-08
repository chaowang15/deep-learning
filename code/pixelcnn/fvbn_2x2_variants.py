"""Sections 4.2 / 4.3: the 2x2 RGB example of fvbn_2x2.py with logits_all() replaced by a GRU or a
1D masked convolution. Data, loss, training loop and sampling are identical to fvbn_2x2.py.

    python code/pixelcnn/fvbn_2x2_variants.py rnn
    python code/pixelcnn/fvbn_2x2_variants.py cnn
"""
import math
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

kind = sys.argv[1] if len(sys.argv) > 1 else "rnn"
torch.manual_seed(0)
D, K = 12, 256

palette = torch.tensor([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]])
colour = torch.randint(0, 4, (5000,))
x = palette[colour][:, None, None, :].expand(-1, 2, 2, -1).reshape(-1, D)

if kind == "rnn":
    # ---------- 4.2: GRU reads x_1 .. x_{i-1}; its state at step i predicts x_i ----------
    emb = nn.Embedding(K + 1, 32)                                 # 256 values + START token (= 256)
    rnn = nn.GRU(32, 128, batch_first=True)
    head = nn.Linear(128, K)
    params = [*emb.parameters(), *rnn.parameters(), *head.parameters()]

    def logits_all(x):
        start = torch.full((x.shape[0], 1), K)
        inp = torch.cat([start, x[:, :-1]], dim=1)                # shift right: step i reads x_{i-1}
        h, _ = rnn(emb(inp))                                      # [B, 12, 128], step i summarises x_<i
        return head(h)                                            # [B, 12, 256]

else:
    # ---------- 4.3: masked convolution over the 12 values, one forward pass for all i ----------
    class MaskedConv1d(nn.Conv1d):
        """mask A: does not see the current position (first layer); mask B: does (later layers)."""
        def __init__(self, mask_type, cin, cout, k):
            super().__init__(cin, cout, k, padding=k // 2)
            mask = torch.ones(k)
            mask[k // 2 + (mask_type == "B"):] = 0                # A: centre and right -> 0; B: right -> 0
            self.register_buffer("mask", mask)

        def forward(self, h):
            return F.conv1d(h, self.weight * self.mask, self.bias, padding=self.padding)

    emb = nn.Embedding(K, 32)
    pos = nn.Parameter(torch.zeros(1, 32, D))                     # convolution alone does not know R/G/B
    net = nn.Sequential(MaskedConv1d("A", 32, 128, 23), nn.ReLU(),   # 23 = 11 left + centre + 11 right
                        MaskedConv1d("B", 128, 128, 3), nn.ReLU(), nn.Conv1d(128, K, 1))
    params = [*emb.parameters(), pos, *net.parameters()]

    def logits_all(x):
        h = emb(x).transpose(1, 2) + pos                          # [B, 32, 12]
        return net(h).transpose(1, 2)                             # [B, 12, 256], column i uses only x_<i


def nll(x):
    lg = logits_all(x)
    return F.cross_entropy(lg.reshape(-1, K), x.reshape(-1), reduction="none").view(-1, D).sum(1)


# causality check: the logits at position i must not change when x_i .. x_12 change
x0 = x[:1].clone(); x1 = x0.clone(); x1[0, 5:] = 7
assert torch.allclose(logits_all(x0)[0, :6], logits_all(x1)[0, :6]), "position i sees x_>=i"

opt = torch.optim.Adam(params, lr=3e-3)
for step in range(501):
    batch = x[torch.randint(0, len(x), (256,))]
    loss = nll(batch).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}  NLL {loss.item():.3f} nats / image")

with torch.no_grad():
    print(f"{kind} model NLL {nll(x).mean():.3f}   data entropy ln 4 = {math.log(4):.3f}")
    s = torch.zeros(8, D, dtype=torch.long)
    for i in range(D):
        p = F.softmax(logits_all(s)[:, i], dim=-1)
        s[:, i] = torch.multinomial(p, 1).squeeze(1)
    print("all 4 pixels equal:", (s.view(8, 4, 3) == s.view(8, 4, 3)[:, :1]).all(dim=(1, 2)).tolist())
