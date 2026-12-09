"""Smallest complete autoregressive (FVBN) model on 2x2 RGB images: 12 values, each a 256-way softmax.

Data: solid-colour images, colour uniform over red / green / blue, so the data entropy is ln 3.
The network sees the earlier values (later ones zeroed) plus a one-hot of the position it predicts.
CPU, about 10 seconds.

    python code/pixelcnn/fvbn_2x2.py
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# 每张图 12 个数（4 个像素 × 3 个通道），每个数 256 类。
# 代码里位置从 0 编号：正文的 x_1, ..., x_12 对应 x[:, 0] 到 x[:, 11]。
D, K = 12, 256
palette = torch.tensor([[255, 0, 0], [0, 255, 0], [0, 0, 255]])               # 红、绿、蓝
# 严格下三角：第 i 行在位置 0, ..., i-1 上是 1，决定预测第 i 个数时能看到哪些数。
visible = torch.tril(torch.ones(D, D), diagonal=-1)
eye = torch.eye(D)


def make_data(n=5000):
    """uint8 图片 [n, 2, 2, 3] -> 整数向量 [n, 12]。

    每张图从 3 种颜色里随机选一种，expand 铺满 2×2，再按“左上、右上、左下、右下，
    像素内 R、G、B”展开。这就是全部的数据处理：标签就是 0–255 的整数类别，不做归一化。
    """
    colour = torch.randint(0, len(palette), (n,))
    imgs = palette[colour][:, None, None, :].expand(-1, 2, 2, -1)    # [n, 2, 2, 3]，4 个像素同色
    return imgs.reshape(-1, D)                                       # [n, 12]


class MLPModel(nn.Module):
    """f_θ(x_<i, i) -> x_i 的 256 个 logits。

    输入 24 维 = 12 维前文 + 12 维位置 one-hot；12 个条件分布共用这一个网络，靠位置区分。
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * D, 128), nn.ReLU(),
                                 nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, K))

    def forward(self, x):
        """[B, 12] 整数图片 -> [B, 12, 256]：一次算出所有 i 的 p(x_i | x_<i) 的 logits。

        对整个 batch 同时构造上表的 12 行：每张图复制成 12 行，第 i 行只留前 i 个数，
        再拼上位置 one-hot。第 i 行的输入里没有 x_i 本身，网络不能“抄答案”。
        """
        B = x.shape[0]
        ctx = (x.float() / 255)[:, None, :] * visible                # [B, 12, 12]：缩放到 [0, 1]，第 i 行只留 x_<i
        pos = eye.expand(B, D, D)                                    # [B, 12, 12]：第 i 行是 one-hot(i)
        return self.net(torch.cat([ctx, pos], dim=-1))               # [B, 12, 256]


def nll(model, x):
    """每张图的负对数似然 -log p(x) = 12 个交叉熵之和，单位 nats。

    把 logits 和标签摊平成 B × 12 个普通的 256 类分类样本，逐个算
    -log softmax(logits)[x_i]，再按图把 12 个加起来。
    """
    lg = model(x)
    return F.cross_entropy(lg.reshape(-1, K), x.reshape(-1), reduction="none").view(-1, D).sum(1)


def train(model, x, steps=501, batch_size=256, lr=3e-3):
    """最大似然（式 (1)）= 最小化平均 NLL。

    第 0 步 NLL 约 66.4 ≈ 12 ln 256 = 66.5：初始网络对 256 个值几乎一视同仁。
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        batch = x[torch.randint(0, len(x), (batch_size,))]
        loss = nll(model, batch).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            print(f"step {step:3d}  NLL {loss.item():.3f} nats / image")


@torch.no_grad()
def evaluate(model, x):
    # 训练完约 1.105，几乎到了下限 ln 3 = 1.099：基本学到了数据分布。
    print(f"model NLL {nll(model, x).mean():.3f}   data entropy ln 3 = {math.log(3):.3f}")
    # 对照：第 3.2 节的模型 A。先把每个像素换成颜色编号 c，
    # 再让 4 个像素各自按训练集里的颜色频率独立取色。NLL ≈ ln 81 = 4.394：
    # 每个像素单看都对，但不知道像素之间的关系。
    c = (x.view(-1, 4, 1, 3) == palette).all(-1).float().argmax(-1)       # [N, 4]：每个像素的颜色编号
    freq = torch.stack([(c == k).float().mean(0) for k in range(len(palette))], 1)   # [4 个像素, 3 种颜色]
    ind = -torch.log(freq[torch.arange(4), c]).sum(1).mean()
    print(f"independent-pixels baseline NLL {ind:.3f}   ln 81 = {math.log(81):.3f}")
    # 一张图的概率 p(x) = exp(-NLL(x))：全红图约 0.341（真实值 1/3 ≈ 0.333）；
    # 左列红、右列蓝的图训练集里没有，概率只有约 5.8e-9。
    red = palette[0].repeat(4)[None]
    mixed = torch.cat([palette[0], palette[2], palette[0], palette[2]])[None]
    print(f"p(solid red) = {torch.exp(-nll(model, red)).item():.3f}   "
          f"p(red/blue mix) = {torch.exp(-nll(model, mixed)).item():.1e}")


@torch.no_grad()
def sample(model, n=8):
    """一个数一个数地生成。

    从全 0 开始，第 i 步用已采出的前 i 个数算第 i 行的 softmax，采一个值写回 s[:, i]。
    模型每次都算 12 行，但第 i 行只看得到 s 的前 i 个数，后面还没采的 0 不影响它。
    12 步必须一步接一步，这就是“生成是串行的”。
    """
    s = torch.zeros(n, D, dtype=torch.long)
    for i in range(D):
        p = F.softmax(model(s)[:, i], dim=-1)
        s[:, i] = torch.multinomial(p, 1).squeeze(1)
    return s


def main():
    torch.manual_seed(0)
    x = make_data()
    model = MLPModel()
    train(model, x)
    evaluate(model, x)
    s = sample(model).view(-1, 4, 3)
    # 8 个样本都应是 3 种颜色之一，并且 4 个像素同色。
    print(s[:, 0].tolist())                                          # 每个样本左上角像素的颜色
    print("all 4 pixels equal:", (s == s[:, :1]).all(dim=(1, 2)).tolist())


if __name__ == "__main__":
    main()
