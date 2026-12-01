# grids：体素、哈希网格与 Triplane

对应博客文章 [显式与混合表示：体素、哈希网格与 Triplane](https://chaowang15.github.io/deep-learning/triplane/)。依赖 PyTorch 和 matplotlib，以及 `../nerf/`（场景、位置编码、分层采样、体渲染、评测）和 `../geom3d/camera.py`。全部是纯 PyTorch，没有自定义 CUDA。

| 文件 | 内容 |
|---|---|
| `grids.py` | 手写的三线性插值和 `grid_sample` 版本；`DenseGrid`（稠密特征体素）、`HashGrid`（多分辨率哈希编码，2D / 3D）、`Triplane`（求和 / 相乘 / 拼接）、`VMGrid`（TensoRF 的 VM 分解）；Instant-NGP 式的小解码器 `GridField`；简化的占据网格 `OccupancyGrid`；参数量的手算公式 |
| `train.py` | NeRF 篇的场景上，约 60 万参数的预算下比较 NeRF MLP、体素、哈希网格、Triplane（六个设置），记录测试 PSNR 随训练时间的变化 |
| `fit2d.py` | 二维实验：哈希编码 vs 位置编码拟合一张 256×256 的图像（隔行隔列训练，其余像素测试），含碰撞（`T = 2^10`）和 `N_max` 过大的对照 |
| `grids_checks.py` | 数值检查：手算例子、`grid_sample` 和 `align_corners` 约定、仿射函数精确、哈希下标范围和 uint32 一致、参数量、平面的坐标对应、VM 与 Triplane 的等价、鬼影、秩、占据网格、各设置的前向；不训练，约 1 秒 |
| `figs.py` | 文章中的实验图（PSNR 曲线、渲染结果、二维实验），只画图 |

```bash
cd code/nerf && python scene.py --res 100 --n-train 100 && cd ../grids   # NeRF 篇的场景，几秒
python grids_checks.py                    # -> assets/triplane/checks.json，约 1 秒
python train.py all --device cuda         # -> assets/triplane/<设置>.json、ckpt/<设置>.pt
python fit2d.py --device cuda             # -> assets/triplane/fit2d.json、ckpt/fit2d.pt
python figs.py                            # -> assets/triplane/*.png
```

`train.py` 每个设置 2 万步、每步 2048 条射线、每条射线 256 个采样点，单卡估计 10–30 分钟（按计算量估算，未实测）；`train.py hash --steps 300 --device cpu` 可以在 CPU 上做冒烟测试。`ckpt/` 不进 git。
