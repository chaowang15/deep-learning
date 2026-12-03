# 计划和待办

不发布到网站（`_config.yml` 里 exclude）。写作规范见 [README](README.md#写作规范)。

## 待办

- [x] 三维视觉系列：NeRF、3D Gaussian Splatting、显式与混合表示（体素、哈希网格、Triplane）已完成，GPU 实验结果（A100-80GB，纯英文数据图）已全部回填进文章。
- [x] 三维动画基础（骨骼、蒙皮、IK、retargeting）：`3d-animation/`、`code/anim/`，已完成。可以补的：以后写神经网络 avatar 时把第 12.3 节展开。
- [ ] 三维生成系列（新分类“三维生成”，排在“三维视觉”之后；每篇中英文一起写；调研笔记在 `_notes/3d-generation-survey.md`）：
  1. ~~全景：从 SDS 到多视角重建~~（已完成：`3dgen-overview/`、`en/3dgen-overview/`、`code/3dgen/`；第 9.4 节的 GPU 实验待跑，见下面）
  2. ~~从场到 mesh：SDF、watertight 化与表面提取~~（已完成：`3dgen-mesh/`、`code/3dgen/contour.py`，只有中文版；标题《从 mesh 到训练数据，再从场回到 mesh》）
  3. ~~Vecset 路线~~（已完成：`3dgen-vecset/`、`code/3dgen/vecset2d.py`）
  4. ~~稀疏体素路线~~（已完成：`3dgen-sparse/`、`code/3dgen/sparse_voxels.py`）
  5. ~~纹理与 PBR 材质~~（已完成，拆成两篇：`3dgen-texture-mv/`（`code/3dgen/texture_bake.py`）和 `3dgen-pbr/`（`code/3dgen/pbr_shading.py`）；只有中文版。没细读的：CLAY 材质模型、Paint3D、RomanTex、DreamMat、TEXTRIX，Hunyuan3D 2.1 的 PBR 结构来自摘要式阅读）
  6. ~~艺术家风格的 mesh 和可用资产~~（已完成：`3dgen-assets/`、`code/3dgen/mesh_tokens.py`，只有中文版。没逐项核对的：MeshAnything、DeepMesh 后半部分，Hunyuan3D Studio 的部件、多边形、UV 三节，ARMO 没有作者名单）
  - 另加一篇基础：~~UV 和贴图~~（`uv-texture/`、`code/3dgen/uv_atlas.py`，放在“三维视觉”的 3d-basics 之后；作者 2026-12-02 要求展开 UV、烘焙、贴图编辑，位置待作者确认）
  - 可以补的：GPU 上对 TRELLIS.2 的输出依次跑 DeepMesh 或 MeshAnything V2 重拓扑、PartUV、UniRig 绑定，记录每一步在哪里失败
- [x] “快速生成”分类目前只有一致性模型一篇；DMD 等蒸馏方法在“视频与数字人”的 fast-video-diffusion 里。已调整分类：把 `consistency-models` 并入“扩散模型核心”，删掉单篇分类。
- [x] 把 `gpt2-from-scratch` 原第 13 节“手写反向传播”（约 440 行）拆成独立一篇：`gpt2-backprop/`，并同步更新 `gpt2-from-scratch/`、`_data/series.yml`、`_data/glossary.yml` 与站内链接。

## GPU 待跑实验

本机（笔记本）不跑训练。下面的实验代码已写完，需要在有 GPU 的机器上运行，跑完后按“更新文章”一栏改文章。

### ~~NeRF（`nerf/index.md` 第 9 节）~~（已完成，2026-12-03 已回填）

- 命令（在 `code/nerf/` 下）：
  ```bash
  python nerf_checks.py                            # 先确认环境，几秒
  python scene.py --res 100 --n-train 100          # 生成照片，几秒
  python nerf.py all --preset gpu --device cuda    # 四个设置依次跑：full no_pe no_hier no_viewdir
  python pe_fit.py --device cuda                   # 二维位置编码实验
  python figs.py                                   # 画图，几秒
  ```
- 预计：单卡（A100 级），每个设置 20–60 分钟（`no_hier` 只有一个网络，约一半），四个共 1.5–3.5 小时；显存估计 4–8 GB（每步 2048 条射线 × 256 次查询，8 层 × 256 的 MLP）；`pe_fit.py` 约 1 分钟。都是按计算量估算的，没有实测。如果太慢，先用 `--steps 10000` 跑一遍看曲线。
- 产出：`assets/nerf/{full,no_pe,no_hier,no_viewdir}.json`（测试 PSNR、深度误差、训练曲线、时间、参数量）、`assets/nerf/pe_fit.json`、`assets/nerf/{renders,curves,ray_weights,pe_fit}.png`；`code/nerf/ckpt/*.pt` 不进 git。
- 更新文章：
  - 第 8 节开头的“实验结果待补”引用块删掉，改成一句话说明硬件和总耗时。
  - 第 8.1 节表格里的“训练”一行补上实际的每步时间和硬件。
  - 第 8.2 节“预期”保留，后面加一段“结果”对照预期（哪些符合、哪些不符合）。
  - 第 8.3 节：结果表（设置 / 测试 PSNR / 深度误差 / 训练时间 / 参数量）、`renders.png`、`curves.png`，按图注规范写 figcaption。`figs.py` 默认画测试视角 0 和 3（`VIEWS=0,3`），挑高光明显的视角。
  - 第 8.4 节：`ray_weights.png`。`figs.py` 取测试视角 0 中间偏上的像素，先确认它打在球上（图里会画真实表面位置），不是的话改 `pi, pj`。
  - 第 8.5 节：`pe_fit.png` 和 L 的表。
  - 第 8.6 节局限、第 10 节总结表、第 12 节要点回顾里加上实验结论；`code/README.md` 和 `code/nerf/README.md` 里的耗时改成实测值。
  - 本机冒烟测试（`--preset cpu`，48×48、60 张训练图、3000 步，4 线程 CPU 191 秒）完整模型测试 PSNR 24.50 dB，写在第 8.3 节；GPU 结果出来后可以删掉这句。

### ~~3D Gaussian Splatting（`3dgs/index.md` 第 8 节）~~（已完成，2026-12-03 已回填）

- 命令（在 `code/gs/` 下）：
  ```bash
  python gs_checks.py                                    # 先确认环境，约 1 秒
  python ../nerf/scene.py --res 100 --n-train 100        # 和 NeRF 篇同一组照片（已有可跳过）
  pip install gsplat
  python train_gs.py all --backend gsplat --device cuda  # full no_densify sh0 random_init
  python train_gs.py full --backend torch --device cuda  # 本文的 PyTorch 光栅化器作对照
  python train_gs.py compare --device cuda               # NeRF 渲染时间，需要先跑完 NeRF 实验
  python figs.py results                                 # 画图并打印 Markdown 表格
  ```
- 预计：gsplat 后端每个设置 3–10 分钟，四个约半小时，显存 < 4 GB；PyTorch 后端（高斯数上限 2 万，像素分 4096 一批 + checkpoint）10–30 分钟、显存 2–6 GB。都是按计算量估算，没有实测。gsplat 的调用按 1.x 的 `rasterization` 接口写的，没有实际运行过，第一次跑先用 `--steps 600` 确认能走通（会经过一次增密）。
- 产出：`assets/3dgs/{full,no_densify,sh0,random_init}.json`、`full_torch.json`、`compare.json`、`renders.png`、`curves.png`；`code/gs/ckpt/*.pt` 不进 git。
- 更新文章：
  - 第 7 节开头的“实验结果待补”引用块删掉，改成一句话说明硬件和总耗时；第 7.1 节表格补上实测的每步时间。
  - 第 7.3 节“预期”保留，后面加“结果”对照预期。
  - 第 7.4 节：`figs.py results` 打印的表、`renders.png`、`curves.png`（写 figcaption）；如果 PSNR 和高斯个数异常（比如增密几乎不发生），先检查 100×100 分辨率下的梯度阈值，在文中说明是否调过。
  - 第 7.5 节：NeRF 对比表（PSNR、训练时间、渲染时间、模型大小）；`full_torch.json` 和 gsplat 的差别写一句。
  - 第 9 节总结、第 11 节要点回顾加实验结论；`code/README.md`、`code/gs/README.md` 的耗时改成实测值。
### ~~显式与混合表示：体素、哈希网格与 Triplane（`triplane/index.md` 第 9 节）~~（已完成，2026-12-03 已回填）

- 命令（在 `code/grids/` 下；先在 `code/nerf/` 下生成 NeRF 篇的场景）：
  ```bash
  (cd ../nerf && python scene.py --res 100 --n-train 100)   # 和 NeRF 篇共用 data/scene.pt
  python grids_checks.py                    # 先确认环境，约 1 秒
  python train.py all --device cuda         # 六个设置：mlp voxel hash triplane triplane_prod hash_occ
  python fit2d.py --device cuda             # 二维实验，五个设置
  python figs.py                            # 画图，几秒
  ```
- 预计：单卡（A100 级），每个设置 10–30 分钟（2 万步 × 2048 条射线 × 256 个采样点；包围盒外不查询），六个共 1.5–3 小时；显存估计 4–10 GB（纯 PyTorch 的哈希编码每层都保存 8 个下标和权重，最吃显存）；`fit2d.py` 共 1–2 分钟。都是按计算量估算的，没有实测。太慢的话先用 `--steps 5000` 看曲线。
- 产出：`assets/triplane/{mlp,voxel,hash,triplane,triplane_prod,hash_occ}.json`（测试 PSNR、深度误差、训练曲线 `[步数, 训练秒数, batch PSNR, 2 个视角的测试 PSNR]`、参数量、每条射线实际查询的点数 `queried_per_ray`、GPU 型号）、`assets/triplane/fit2d.json`、`assets/triplane/{curves,renders,fit2d}.png`；`code/grids/ckpt/*.pt` 不进 git。
- 更新文章：
  - 第 8 节开头的“实验结果待补”引用块删掉，改成一句话说明硬件和总耗时。
  - 第 8.1 节“共同的设置”补上实际的每步时间。
  - 第 8.2 节“预期”保留，第 8.3 节写结果：表（设置 / 测试 PSNR / 深度误差 / 训练时间 / 每步时间 / 参数量 / `queried_per_ray`）、`curves.png`、`renders.png`，并逐条对照预期（尤其是“按时间看差距比论文小”和“Triplane 在这个场景上占便宜”两条）。`figs.py` 默认画测试视角 0（`VIEW=3 python figs.py` 换视角）。
  - 第 8.4 节：`fit2d.png` 和结果表（训练、留出 PSNR，训练时间），对照三条预期。
  - 第 8.5 节局限、第 10 节总结、第 12 节要点回顾里加上实验结论；`code/README.md` 和 `code/grids/README.md` 里的耗时改成实测值。
  - 如果 `mlp` 和 NeRF 篇 `no_hier` 的结果差别很大，检查包围盒的影响并在第 8.3 节说明。

### 三维生成全景（`3dgen-overview/index.md` 第 9.4 节，英文版同节）

- 命令（在 [InstantMesh](https://github.com/TencentARC/InstantMesh) 仓库的根目录下，先按它的 README 装好依赖；权重第一次运行时从 HuggingFace 自动下载）：
  ```bash
  python <本仓库>/code/3dgen/mv_inconsistency.py gen --inputs examples --seeds 0 1 2 3   # Zero123++，每张图 4 个种子
  python <本仓库>/code/3dgen/mv_inconsistency.py recon                                  # InstantMesh 重建、换视角、4 视角
  python <本仓库>/code/3dgen/mv_inconsistency.py summary                                # 汇总 + 中文图
  FIG_LANG=en python <本仓库>/code/3dgen/mv_inconsistency.py summary                    # 英文图
  ```
- 预计（估算，未实测）：单卡 24 GB 显存足够（Zero123++ fp16 约 8–10 GB，InstantMesh large 重建加渲染约 10–16 GB，两个阶段分开跑）；生成每张图每个种子 75 步约 5–10 秒，重建每次几秒，每张图共 1 + 4 + 6 + 1 = 12 次重建；8 张图共 15–30 分钟。脚本按 InstantMesh 2024 年的 `run.py` 和 `src/` 接口写的，没有运行过，第一次先用 `--max-images 1 --seeds 0 1` 走通。
- 产出：`mv_exp/`（InstantMesh 目录下：视角图、`results.json`、`meshes.npz`，不进 git）；`assets/3dgen-overview/mv_inconsistency.json`、`mv_inconsistency.png`、`mv_inconsistency-en.png`（复制回本仓库）。
- 更新文章（中英文两版都改）：
  - 第 8.4 节的“实验结果待补”引用块删掉，改成一句话说明硬件、输入图（InstantMesh 的 `examples/`）和总耗时。
  - “预期”保留，后面加“结果”：`mv_inconsistency.png` 和一张表（每个视角的种子间标准差、mask IoU、换掉该视角后的 Chamfer 距离；两个种子完整重建之间的距离；4 视角对 6 视角），逐条对照预期。
  - 第 8.5 节局限、第 9 节总结、第 11 节要点回顾里加上实验结论；`code/README.md` 和 `code/3dgen/README.md` 里的耗时改成实测值。
  - 如果 `forward_geometry` 渲染出的图和生成视角的朝向对不上（mask IoU 普遍很低），先检查 `spherical_camera_pose` 和 Zero123++ 视角顺序是否一致，在文中说明。

- [x] 手机宽度（390px）下，文章页会因为宽表格、代码块和长公式横向滚动。已修复：给表格加 `.note-table-wrap` 横向滚动容器，给 display/inline MathJax、代码块、`<figure>`/`<svg>` 加 `max-width: 100%` 与横向滚动，并在 `html, body` 上加 `overflow-x: clip`（不破坏 `position: sticky`）。

### 英文版的实验图（P2 暂缓；未来批量在 DevSpace 重跑）

这些早期实验的画图脚本要读训练好的模型权重，权重当时在云端机器的 `/tmp` 里没有留存，因此目前缺少纯英文图。这些实验都是 **CPU 量级**（每个几分钟到十几分钟），不需要 GPU，未来统一在 DevSpace 上跑预计总耗时不到 1 小时。

**未来重跑时的执行约定（来自 GPU Runner 经验总结）**：
1. **权重改存 `ckpt/`，画图不重写 `.json`**：重训时把权重保存到各实验目录下的 `ckpt/`（`*.pt` 已在 `.gitignore` 中），并尽量改造画图脚本使其只读 `.json` 和 `ckpt/`、不再覆盖重写 `.json`，避免日后微调排版还得重训。
2. **数字一致性处理**：重训后印在图上的指标（PSNR / FID 等）可能因随机性出现细微变化。届时二选一：（a）只拉回 `*-en.png`、`git checkout` 还原被重写的 `.json` 并接受细微数字差异；或（b）按全站**纯英文数据图**新规范，直接用新出的纯英文图同时替换中英文两版，并同步更新正文数字。
3. **Linux 字体**：纯英文图（`FIG_LANG=en`）不受中文字体限制；若在 Linux 上画中文图需安装 `fonts-wqy-zenhei`，且该字体缺上标数字与数学负号，对数坐标轴需单独处理（参考 `code/grids/figs.py`）。

| 文章 | 图片 | 训练 | 画图 |
|---|---|---|---|
| generative-models-1-vae | `vae_recon_samples.png`、`vae_latent2d.png` | `code/vae/vae_exp.py`（几个 VAE，CPU 每个不到 1 分钟） | `FIG_LANG=en python code/vae/vae_figs.py` |
| generative-models-1-vae | `vq_recon.png`、`vq_samples.png` | `code/vae/vqvae_exp.py`（CPU 约 16 分钟） | `FIG_LANG=en python code/vae/vq_figs.py` |
| generative-models-2-gan | `fmnist_samples.png`、`fmnist_curves.png` | `code/gan/mnist_gan.py`（CPU 约 9 分钟） | `FIG_LANG=en python code/gan/gan_figs.py` |
| generative-models-2-gan | `toy_8gaussians.png` | 图在 `code/gan/toy_exp.py` 末尾顺带画出 | `FIG_LANG=en python code/gan/toy_exp.py`；它会重写 `assets/generative-models-2-gan/toy_results.json`，跑完用 `git checkout` 还原 json |
| flow-matching | `toy_paths.png`、`toy_steps.png` | `code/flow/toy_exp.py`（二维玩具实验，读 `/tmp/flow_toy.pt`） | `FIG_LANG=en python code/flow/toy_figs.py` |
| flow-matching | `fmnist_steps.png`、`fmnist_solvers.png`、`fmnist_curve.png` | `code/flow/fmnist_fm.py`（读 `/tmp/flow_fmnist.pt`；`fmnist_curve` 只读 `fmnist_train.json`，但在同一个脚本里） | `FIG_LANG=en python code/flow/fmnist_figs.py`；它会重写 `assets/flow-matching/fmnist_results.json`，跑完用 `git checkout` 还原 |
| score-sde | `toy_langevin.png`、`toy_score_error.png`、`toy_samplers.png`、`toy_paths.png` | `code/score/toy_exp.py`（写 `/tmp/score_e1.pt`、`/tmp/score_paths.pt`） | `FIG_LANG=en python code/score/toy_figs.py` |
| score-sde | `fmnist_eta.png`、`fmnist_grid.png` | `code/dit/train_unet_cont.py`（`/tmp/unet_cont.pt`）和 FashionMNIST 分类器（`/tmp/fmnist_clf.pt`） | `FIG_LANG=en python code/score/fmnist_sde.py`；它会重写 `fmnist_results.json`，跑完用 `git checkout` 还原 |
| vit-clip | `pos_embed_sim.png`、`clip_retrieval.png`、`clip_zeroshot_matrix.png` | `code/vitclip/exp_data_size.py`、`exp_clip.py`（各约 4 分钟 CPU，写 `/tmp/vit_60000.pt`、`/tmp/clip_tiny.pt`） | `FIG_LANG=en python code/vitclip/figs.py`；它会重写 `pos_embed_stats.json`，跑完用 `git checkout` 还原。`data_size`、`clip_curves` 的英文版已生成 |
| dit | `dit_vs_unet.png`、`dit_curves.png`、`dit_longer.png`、`dit_vs_unet_7500.png`、`dit_curves_7500.png` | `code/dit/` 的训练脚本（`/tmp/dit_*.pt`），以及上面的 `unet_cont.pt`、`flow_fmnist.pt`、`fmnist_clf.pt` | `FIG_LANG=en python code/dit/eval_figs.py`、`eval_longer.py`、`eval_7500.py`；会重写 `eval_results.json`，跑完用 `git checkout` 还原 |

## 需要重画或替换的图

文字已经按正确的内容改过，图注里也说明了问题，图本身还没动。

画错的（已全部重画并更新中英文图注，2026-12-02）：

- [x] `assets/diffusion-study/reverse-process-steps.png`
- [x] `assets/diffusion-study/forward-process-steps.png`
- [x] `assets/diffusion-study/beta-schedule-linear-vs-scaled.png`
- [x] `assets/transformer-study/rnn-single-layer.png`、`rnn-two-layer.png`
- [x] `assets/transformer-study/qk-scores-phi.png`
- [x] `assets/generative-models/vae-full-picture.png`

建议重画成本站风格的（内容没错，是课件截图或第三方图，已全部替换为无衬线自绘 SVG，2026-12-03）：

- [x] transformer-study：已补本站风格完整编码器-解码器结构 SVG。
- [x] VAE / GAN：`cs231n-vae-forward.png`、`cs231n-vae-reparameterization.png`、`cs231n-vae-decoder-generative-process.png`、`cs231n-gan-two-player-game.png` 已全部替换为本站风格无衬线 SVG。

来源待确认（已全部替换为本站自绘 SVG，2026-12-03）：

- [x] `assets/diffusion-study/sunflower-example.png`、`assets/transformer-study/padding-mask.png`：已替换为本站自绘无衬线 SVG。
- [x] `assets/generative-models/vae-full-picture.png` 与 `beta-schedule-linear-vs-scaled.png` 已重画自绘，不再依赖外部来源。

## 待确认

- [x] metrics 篇实验表里 KID 一列按“原始值，未乘 10³”标注：已核对 `code/metrics/metrics.py` 与 `assets/metrics/*.json`，确为原始 MMD² 未乘 10³。
- [ ] gpt2-from-scratch 第 13 节“logits 相关约 8 GB”的拆分（bf16 logits + fp32 副本 + fp32 梯度）是按总数反推的，没有实测。
- [x] 用本机 `/Users/chaowang/Develop/venv_aas` 跑完了 14 个轻量 `*_checks.py`（`math/geom3d/anim/nerf/gs/grids/llama/train/moe/tp/vit/clip/dit/pixelcnn` 全部 OK；`nn_checks.py` 含小训练超时未在本机跑完）。

