# 3dgen：三维生成

对应博客文章 [三维生成全景：从 SDS 到多视角重建](https://chaowang15.github.io/deep-learning/3dgen-overview/)（三维生成系列第 1 篇）和 [从 mesh 到训练数据，再从场回到 mesh](https://chaowang15.github.io/deep-learning/3dgen-mesh/)（第 2 篇）。`toy2d.py` 和 `figs.py` 只依赖 NumPy 和 matplotlib；`mv_inconsistency.py` 需要 GPU 和 [InstantMesh](https://github.com/TencentARC/InstantMesh) 的环境。

| 文件 | 内容 |
|---|---|
| `toy2d.py` | 二维玩具：解析的高斯混合当作精确的扩散先验（score 有闭式），恒等渲染器，SDS 和粒子版 VSD（粒子分布的 score 用核密度精确算出，相当于训练到完美的 LoRA）；`check` 做数值检查，`run` 跑 8 个设置和 CFG 扫描 |
| `figs.py` | 文章中的两张图（最终粒子、CFG 扫描），只读 `toy2d.json`；`FIG_LANG=en` 生成 `*-en.png` |
| `contour.py` | 第 2 篇《从 mesh 到训练数据，再从场回到 mesh》：解析 SDF（旋转立方体、球、开放圆盘的 UDF），二维 Marching Squares 和 Dual Contouring，三维 Dual Contouring（QEF），和 scikit-image 的 Marching Cubes 对比，UDF 减偏移的双层问题；`check` 做数值检查，`run` 写 `assets/3dgen-mesh/contour.json` |
| `contour_figs.py` | 第 2 篇的四张图，读 `contour.json` |
| `vecset2d.py` | 第 3 篇《Vecset 路线》：二维 vecset VAE（FPS 点查询或可学习查询、KL 瓶颈、交叉注意力解码 TSDF），5 个设置；`check` 检查形状、FPS、置换不变性，`run` 训练（4 线程约 30 分钟，需要 PyTorch）写 `assets/3dgen-vecset/vecset2d.json` |
| `vecset2d_figs.py` | 第 3 篇的三张图和注意力局部性统计，读 `/tmp/vecset2d_*.pt` |
| `sparse_voxels.py` | 第 4 篇《稀疏体素路线》：解析距离函数上的活跃体素统计、由粗到细剪枝、space-to-channel 打包；约 20 秒 |
| `sparse_voxels_figs.py` | 第 4 篇的两张图 |
| `texture_bake.py` | 第 5 篇上《多视角贴图》：圆环的 UV 图集、多视角渲染、按入射角加权烘焙、UV 补洞和表面补洞对比 |
| `texture_bake_figs.py` | 第 5 篇上的三张图 |
| `pbr_shading.py` | 第 5 篇下《PBR 材质》：glTF 金属度-粗糙度 BRDF（GGX、Schlick、Smith），材质球、烤进光照的贴图换光、朴素去光照；`check` 做 BRDF 检查，`run` 约 3 秒并出图 |
| `uv_atlas.py` | 《UV 和贴图》：LSCM 展开、xatlas 图集（`max_cost` 和噪声扫描）、重新打包（整数/亚像素平移、缩放、旋转）、往返重采样误差、顶点色和点云烘焙、扩边对 mipmap 的影响、高模到低模的法线烘焙（cage 扫描）；`check` 做数值检查，`run` 约 45 秒，需要 trimesh、xatlas、SciPy |
| `uv_atlas_figs.py` | 《UV 和贴图》的七张图，读 `/tmp/uv_atlas_figs.pkl` |
| `mesh_tokens.py` | 第 6 篇《可用资产》：同一个 mesh 的五种序列写法（朴素 9 token、相邻面接力、分块、两者加块坐标）各要多少 token，量化位数和退化面；`check` 做数值检查，`run` 约 4 秒，需要 trimesh 和 fast-simplification |
| `mesh_tokens_figs.py` | 第 6 篇的一张图，读 `mesh_tokens.json` |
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

第 3–5 篇的实验（CPU；第 3 篇需要 PyTorch，其余只需要 NumPy 和 matplotlib）：

```bash
cd code/3dgen
python vecset2d.py check && python vecset2d.py run && python vecset2d_figs.py
python sparse_voxels.py check && python sparse_voxels.py run && python sparse_voxels_figs.py
python texture_bake.py check && python texture_bake.py run && python texture_bake_figs.py
python pbr_shading.py check && python pbr_shading.py run
```
