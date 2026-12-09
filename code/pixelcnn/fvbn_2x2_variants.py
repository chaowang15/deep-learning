"""Sections 4.2 / 4.3: the 2x2 RGB example of fvbn_2x2.py with MLPModel replaced by a GRU or a
1D masked convolution. Data, loss, training, evaluation and sampling are reused from fvbn_2x2.py.

    python code/pixelcnn/fvbn_2x2_variants.py rnn
    python code/pixelcnn/fvbn_2x2_variants.py cnn
"""
import math
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from fvbn_2x2 import D, K, make_data, nll, sample, train


class GRUModel(nn.Module):
    """4.2: the GRU reads x_1 .. x_{i-1}; its state at step i predicts x_i."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(K + 1, 32)                        # 256 values + START token (= 256)
        self.rnn = nn.GRU(32, 128, batch_first=True)
        self.head = nn.Linear(128, K)

    def forward(self, x):                                         # [B, 12] -> [B, 12, 256]
        start = torch.full((x.shape[0], 1), K)
        inp = torch.cat([start, x[:, :-1]], dim=1)                # shift right: step i reads x_{i-1}
        h, _ = self.rnn(self.emb(inp))                            # [B, 12, 128], step i summarises x_<i
        return self.head(h)


class MaskedConv1d(nn.Conv1d):
    """mask A: does not see the current position (first layer); mask B: does (later layers)."""

    def __init__(self, mask_type, cin, cout, k):
        super().__init__(cin, cout, k, padding=k // 2)
        mask = torch.ones(k)
        mask[k // 2 + (mask_type == "B"):] = 0                    # A: centre and right -> 0; B: right -> 0
        self.register_buffer("mask", mask)

    def forward(self, h):
        return F.conv1d(h, self.weight * self.mask, self.bias, padding=self.padding)


class CNNModel(nn.Module):
    """4.3: masked convolution over the 12 values, one forward pass for all i."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(K, 32)
        self.pos = nn.Parameter(torch.zeros(1, 32, D))            # convolution alone does not know R/G/B
        self.net = nn.Sequential(MaskedConv1d("A", 32, 128, 23), nn.ReLU(),   # 23 = 11 left + centre + 11 right
                                 MaskedConv1d("B", 128, 128, 3), nn.ReLU(), nn.Conv1d(128, K, 1))

    def forward(self, x):                                         # [B, 12] -> [B, 12, 256]
        h = self.emb(x).transpose(1, 2) + self.pos                # [B, 32, 12]
        return self.net(h).transpose(1, 2)                        # column i uses only x_<i


def check_causal(model, x):
    """The logits at position i must not change when x_i .. x_12 change."""
    x0 = x[:1].clone(); x1 = x0.clone(); x1[0, 5:] = 7
    with torch.no_grad():
        assert torch.allclose(model(x0)[0, :6], model(x1)[0, :6]), "position i sees x_>=i"


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "rnn"
    torch.manual_seed(0)
    x = make_data()
    model = GRUModel() if kind == "rnn" else CNNModel()
    check_causal(model, x)
    train(model, x)
    with torch.no_grad():
        print(f"{kind} model NLL {nll(model, x).mean():.3f}   data entropy ln 3 = {math.log(3):.3f}")
    s = sample(model).view(-1, 4, 3)
    print("all 4 pixels equal:", (s == s[:, :1]).all(dim=(1, 2)).tolist())


if __name__ == "__main__":
    main()
