# gs：3D Gaussian Splatting

对应博客文章 [3D Gaussian Splatting：用三维高斯实时渲染辐射场](https://chaowang15.github.io/deep-learning/3dgs/)。依赖 PyTorch 和 matplotlib，以及 `../geom3d/`（四元数、相机）和 `../nerf/`（合成场景 `scene.py`、对照用的 `volume_render`）。GPU 后端另需 `pip install gsplat`（按 gsplat 1.x 的 `rasterization` 接口写，未实际运行过）。

| 文件 | 内容 |
|---|---|
| `gs.py` | 协方差 Σ = R S Sᵀ Rᵀ、球谐颜色（0–3 阶）、投影（J W Σ Wᵀ Jᵀ + 0.3 I）、不分图块的可微光栅化器（排序、α 混合、提前终止，像素分批 + checkpoint） |
| `train_gs.py` | 点云 / 随机初始化、L1 + D-SSIM、分组学习率的 Adam、自适应密度控制（克隆、分裂、剪枝、不透明度重置）、训练和评测；四个设置（`full`、`no_densify`、`sh0`、`random_init`），`--backend torch` 或 `gsplat`；`compare` 测 NeRF 篇模型的渲染时间 |
| `gs_checks.py` | 数值检查：手算例子和 NeRF 的 `volume_render` 一致、协方差正定、各向同性高斯的投影和半径、线性化 vs 蒙特卡洛、球谐正交归一、顺序无关、gradcheck、从后往前的反向、图块键排序、密度控制；约 1 秒 |
| `figs.py` | `schematic`：文章中的示意图（几秒）；`results`：实验跑完后的渲染对比、曲线和表格 |

```bash
cd code/gs
python gs_checks.py                                    # -> assets/3dgs/checks.json
python figs.py schematic                               # -> assets/3dgs/splat_ewa.png
python ../nerf/scene.py --res 100 --n-train 100        # 和 NeRF 篇同一组照片
python train_gs.py all --backend gsplat --device cuda  # -> assets/3dgs/<设置>.json、ckpt/<设置>.pt
python train_gs.py full --backend torch --device cuda  # -> assets/3dgs/full_torch.json
python train_gs.py compare --device cuda               # -> assets/3dgs/compare.json（需要 ../nerf/ckpt/full.pt）
python figs.py results                                 # -> assets/3dgs/renders.png、curves.png
```

训练按官方默认参数：3 万步，第 500–15000 步每 100 步增密，每 3000 步重置不透明度。gsplat 后端每个设置估计 3–10 分钟，PyTorch 后端（高斯数上限 2 万）估计 10–30 分钟，都是按计算量估算，未实测。
