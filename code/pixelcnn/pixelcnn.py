"""PixelCNN：masked convolution、训练用的 NLL、逐像素采样。见博客 /generative-models/ 第 4 节。"""
import torch, torch.nn as nn, torch.nn.functional as F

class MaskedConv2d(nn.Conv2d):
    """mask 'A'：不看当前像素（第一层）；mask 'B'：可以看当前像素（后面的层）。"""
    def __init__(self, mask_type, *args, **kw):
        super().__init__(*args, **kw)
        kH, kW = self.kernel_size
        mask = torch.ones(kH, kW)
        mask[kH // 2, kW // 2 + (mask_type == 'B'):] = 0   # 当前行：中心（A）或中心右边（B）置 0
        mask[kH // 2 + 1:] = 0                             # 下面所有行置 0
        self.register_buffer('mask', mask[None, None])

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, self.stride, self.padding)

class PixelCNN(nn.Module):
    def __init__(self, c=64, n_layers=6):
        super().__init__()
        layers = [MaskedConv2d('A', 1, c, 7, padding=3), nn.ReLU()]
        for _ in range(n_layers):
            layers += [MaskedConv2d('B', c, c, 3, padding=1), nn.ReLU()]
        layers += [nn.Conv2d(c, 1, 1)]          # 每个像素输出一个 logit：p(x_i = 1 | x_<i)
        self.net = nn.Sequential(*layers)

    def forward(self, x):                       # x: [B, 1, H, W]，取值 0/1
        return self.net(x)

def nll(model, x):                              # 训练：一次前向算出所有像素的条件概率
    return F.binary_cross_entropy_with_logits(model(x), x, reduction='sum') / x.shape[0]

@torch.no_grad()
def sample(model, n, H=28, W=28):               # 生成：H*W 次前向，逐个像素采样
    x = torch.zeros(n, 1, H, W)
    for i in range(H):
        for j in range(W):
            p = torch.sigmoid(model(x)[:, :, i, j])
            x[:, :, i, j] = torch.bernoulli(p)
    return x

