"""检查因果性：位置 (14, 14) 的输出只依赖它之前的像素。"""
import torch
from pixelcnn import PixelCNN

torch.manual_seed(0)
m = PixelCNN()
x = torch.bernoulli(torch.full((1, 1, 28, 28), 0.5)).requires_grad_()
g = torch.autograd.grad(m(x)[0, 0, 14, 14], x)[0][0, 0]
dep = g.abs() > 0
idx = torch.arange(28 * 28).view(28, 28)
print('依赖当前或之后的像素:', bool(dep[idx >= 14 * 28 + 14].any()))
print('实际看到的之前像素个数:', int(dep.sum()), '/', 14 * 28 + 14)
