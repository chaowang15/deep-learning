# 3dgen：三维生成

对应博客文章 [三维生成全景：从 SDS 到多视角重建](https://chaowang15.github.io/deep-learning/3dgen-overview/)（三维生成系列第 1 篇）和 [从 mesh 到训练数据，再从场回到 mesh](https://chaowang15.github.io/deep-learning/3dgen-mesh/)（第 2 篇）。`toy2d.py` 和 `figs.py` 只依赖 NumPy 和 matplotlib；`mv_inconsistency.py` 需要 GPU 和 [InstantMesh](https://github.com/TencentARC/InstantMesh) 的环境。

| 文件 | 内容 |
|---|---|
| `toy2d.py` | 二维玩具：解析的高斯混合当作精确的扩散先验（score 有闭式），恒等渲染器，SDS 和粒子版 VSD（粒子分布的 score 用核密度精确算出，相当于训练到完美的 LoRA）；`check` 做数值检查，`run` 跑 8 个设置和 CFG 扫描 |
| `figs.py` | 文章中的两张图（最终粒子、CFG 扫描），只读 `toy2d.json`；`FIG_LANG=en` 生成 `*-en.png` |
| `contour.py` | 第 2 篇《从 mesh 到训练数据，再从场回到 mesh》：解析 SDF（旋转立方体、球、开放圆盘的 UDF），二维 Marching Squares 和 Dual Contouring，三维 Dual Contouring（QEF），和 scikit-image 的 Marching Cubes 对比，UDF 减偏移的双层问题；`check` 做数值检查，`run` 写 `assets/3dgen-mesh/contour.json` |
| `contour_figs.py` | 第 2 篇的四张图，读 `contour.json` |
| `mv_inconsistency.py` | GPU 实验：Zero123++ v1.2 加 InstantMesh large 做图生 3D，量化多视角不一致（种子间的像素标准差、重投影误差、换掉一个视角后的 Chamfer 距离、4 视角对 6 视角）；**未运行过** |

```bash
cd code/3dgen
python toy2d.py check                     # 数值检查，不到 1 秒
python toy2d.py run                       # -> assets/3dgen-overview/toy2d.json，约 10 秒
python figs.py                            # -> assets/3dgen-overview/toy2d_*.png
FIG_LANG=en python figs.py                # -> toy2d_*-en.png

# GPU：在 InstantMesh 仓库的根目录下运行
python <本仓库>/code/3dgen/mv_inconsistency.py gen --inputs examples --seeds 0 1 2 3
python <本仓库>/code/3dgen/mv_inconsistency.py recon
python <本仓库>/code/3dgen/mv_inconsistency.py summary    # -> assets/3dgen-overview/mv_*
```

`toy2d.py run` 在 2 个 CPU 线程上实测 10.5 秒（SDS 每个设置约 0.24 秒，VSD 约 1.6 秒）。GPU 实验估计单卡 24 GB 显存足够，8 张图 × 4 个种子共 15–30 分钟（按模型规模估算，未实测）。

第 2 篇的实验（依赖 NumPy、SciPy、scikit-image、matplotlib）：

```bash
python contour.py check       # 不到 1 秒
python contour.py run         # -> assets/3dgen-mesh/contour.json，4 个 CPU 线程约 9 秒
python contour_figs.py        # -> assets/3dgen-mesh/*.png
```
