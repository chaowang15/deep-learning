# nerf：神经辐射场

对应博客文章 [NeRF：神经辐射场与体渲染](https://chaowang15.github.io/deep-learning/nerf/)。依赖 PyTorch 和 matplotlib，以及 `../geom3d/camera.py`（内参、`look_at`、逐像素射线）。

| 文件 | 内容 |
|---|---|
| `scene.py` | 合成场景（棋盘格底板、红球、蓝方块、黄柱子，球上有随视角移动的高光），精确光线求交渲染出训练 / 测试照片、位姿和真实深度，写到 `data/scene.pt` |
| `nerf.py` | 位置编码、带跳连的 NeRF MLP、分层采样、体渲染、逆 CDF 采样、粗到细渲染器、训练和评测；四个对照设置（`full`、`no_pe`、`no_hier`、`no_viewdir`），两套规模（`--preset gpu` 是文章的实验，`--preset cpu` 是冒烟测试） |
| `nerf_checks.py` | 数值检查：手算例子、均匀密度的解析透射率、权重和、和逐层 over 合成一致、逆 CDF 采样分布、各设置的形状和参数量；不训练，不到 1 秒 |
| `pe_fit.py` | 二维实验：MLP 拟合一张图像，比较位置编码的频率个数 L（隔行隔列训练，其余像素测试） |
| `figs.py` | 文章中的图（渲染结果和深度图、训练曲线、一条射线上的权重、二维实验），只画图 |

```bash
cd code/nerf
python nerf_checks.py                               # -> assets/nerf/checks.json，几秒
python scene.py --res 100 --n-train 100             # -> data/scene.pt，几秒
python nerf.py all --preset gpu --device cuda       # -> assets/nerf/<设置>.json、ckpt/<设置>.pt
python pe_fit.py --device cuda                      # -> assets/nerf/pe_fit.json、ckpt/pe_fit.pt
python figs.py                                      # -> assets/nerf/*.png
```

`--preset gpu` 用原论文的网络（8 层 × 256）和采样数（64 + 128），每步 2048 条射线、2 万步，单卡每个设置估计 20–60 分钟（按计算量估算，未实测）。`--preset cpu`（4 层 × 128、32 + 64、512 条射线、3000 步，配 `scene.py --res 48 --n-train 60`）在 4 个 CPU 线程上约 3 分钟一个设置。
