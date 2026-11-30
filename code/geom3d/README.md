# geom3d：三维基础

对应博客文章 [三维基础：旋转、坐标变换与相机](https://chaowang15.github.io/deep-learning/3d-basics/)。只依赖 PyTorch 和 matplotlib，CPU 即可。

| 文件 | 内容 |
|---|---|
| `rotations.py` | 旋转矩阵、欧拉角（ZYX）、轴角（Rodrigues / 对数映射）、四元数（Hamilton，w 在前）、6D、9D + SVD 之间的转换；slerp；4×4 刚体变换 |
| `camera.py` | 内参、`look_at`、投影、逐像素射线（OpenCV 约定），OpenGL ↔ OpenCV |
| `geom3d_checks.py` | 数值检查（往返误差、Rodrigues 与矩阵指数、万向节锁、射线穿过投影点等），几秒钟 |
| `rot_regress.py` | 实验：网络输出哪种旋转表示（Zhou et al. 2019 的缩小版），每种表示约 40 秒 |
| `figs.py` | 文章中的两张图 |

```bash
cd code/geom3d
python geom3d_checks.py      # -> assets/3d-basics/checks.json
python rot_regress.py        # -> assets/3d-basics/rot_regress.json
python figs.py               # -> assets/3d-basics/*.png
```
