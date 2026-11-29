"""在二值化 FashionMNIST 上训练一个小 PixelCNN，和"像素独立"基线比较 NLL，并采样。
用法：python pixelcnn_exp.py  （4 核 CPU 约 12 分钟）。数据放在 code/data/FashionMNIST/raw（同 code/vae）。"""
import math, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vae'))
from common import load_fmnist          # noqa: E402
from pixelcnn import PixelCNN, nll, sample

OUT = Path(__file__).resolve().parents[2] / 'assets' / 'generative-models'
torch.manual_seed(0); torch.set_num_threads(4)

xtr, _ = load_fmnist('train'); xte, _ = load_fmnist('test')
xtr = (xtr > 0.5).float(); xte = (xte > 0.5).float()       # 二值化：每个像素 0 或 1

# 基线：每个像素独立的伯努利分布，p_i = 训练集上像素 i 为 1 的比例
p = xtr.mean(0).clamp(1e-4, 1 - 1e-4)
base = -(xte * p.log() + (1 - xte) * (1 - p).log()).sum((1, 2, 3)).mean().item()

model = PixelCNN(c=64, n_layers=6)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
EPOCHS, B = int(sys.argv[1]) if len(sys.argv) > 1 else 3, 128
t0 = time.time()
for ep in range(EPOCHS):
    perm = torch.randperm(len(xtr))
    for k in range(0, len(xtr), B):
        loss = nll(model, xtr[perm[k:k + B]])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        te = sum(nll(model, xte[k:k + 1000]).item() for k in range(0, len(xte), 1000)) / 10
    print(f'epoch {ep + 1}: test NLL {te:.1f} nats/图 ({te / 784 / math.log(2):.3f} bits/dim), {time.time() - t0:.0f}s', flush=True)

print(f'独立像素基线: {base:.1f} nats/图 ({base / 784 / math.log(2):.3f} bits/dim)')
t = time.time(); s = sample(model, 16); print(f'采样 16 张：{28 * 28} 次前向，{time.time() - t:.1f}s')

# 采样图：第 1 行真实（二值化）测试图，第 2 行独立像素基线的采样，第 3 行 PixelCNN 采样
indep = torch.bernoulli(p.expand(16, 1, 28, 28))
rows = [xte[:16], indep, s]
grid = np.ones((3 * 30 + 2, 16 * 30 + 2), np.float32)
for r, imgs in enumerate(rows):
    for c in range(16):
        grid[2 + r * 30:2 + r * 30 + 28, 2 + c * 30:2 + c * 30 + 28] = 1 - imgs[c, 0].numpy()
Image.fromarray((grid * 255).astype(np.uint8)).resize((grid.shape[1] * 3, grid.shape[0] * 3), Image.NEAREST).save(OUT / 'pixelcnn_samples.png')
print('saved', OUT / 'pixelcnn_samples.png')
