# anim：三维动画基础

对应博客文章 [三维动画基础：骨骼、蒙皮、IK 与 retargeting](https://chaowang15.github.io/deep-learning/3d-animation/)。只依赖 NumPy 和 matplotlib（`anim_checks.py` 若装了 PyTorch，会顺便和 `../geom3d/rotations.py` 对照四元数约定）。每个脚本在笔记本 CPU 上几秒内跑完。

| 文件 | 内容 |
|---|---|
| `rig.py` | 旋转和四元数（w 在前，和 `geom3d` 同约定）、4×4 刚体变换、`Skeleton`（层级、绑定姿态、正向运动学） |
| `skinning.py` | LBS、法向量的逆转置、对偶四元数与 DQS、带封口的圆柱网格、体积、两种自动权重（smoothstep、距离衰减） |
| `ik.py` | 平面链的 FK 和雅可比；CCD、FABRIK、雅可比转置 / 伪逆 / 阻尼最小二乘；三维两骨骼解析 IK（极点） |
| `curves.py` | Hermite、Bezier、按关键帧采样（阶梯 / 线性 / Catmull-Rom）；`python curves.py` 画插值曲线图 |
| `bvh.py` | 极简 BVH 解析器和 FK，内含一个三关节的示例文件 |
| `anim_checks.py` | 数值检查（手算例子、四元数约定、绑定姿态、糖纸扭曲、法向量、雅可比、IK、BVH 等），不到一秒 |
| `skin_exp.py` | 实验：圆柱上的 LBS 和 DQS，弯曲和扭转（第 6 节），约 1.5 秒 |
| `fit_weights.py` | 从示例姿态拟合蒙皮权重（每个顶点一个带约束的小最小二乘，第 4.5 节），不到一秒 |
| `ik_exp.py` | 实验：4 节链上比较 6 种 IK 设置（第 9.7 节），不到一秒 |
| `retarget.py` | 实验：把一段程序生成的行走 retarget 到骨长、绑定姿态和局部轴都不同的骨架（第 10.5 节），不到一秒 |
| `figstyle.py` | 画图的公共设置（BLAS 单线程、中文字体、输出目录） |

```bash
cd code/anim
python anim_checks.py
python skin_exp.py       # -> assets/3d-animation/skin_*.png, skin.json
python fit_weights.py    # -> fit_weights.png, fit_weights.json
python ik_exp.py         # -> ik_*.png, ik.json
python retarget.py       # -> retarget_*.png, retarget.json
python curves.py         # -> curves.png
python bvh.py
```

约定：列向量，`G[j] = G[parent] @ L[j]`，蒙皮矩阵 `M[j] = G[j] @ inv(B[j])`；`Skeleton.fk(rot)` 的 `rot[j]` 是叠加在绑定姿态局部旋转 `rest_rot[j]` 之上的动画旋转。
