# GPU 实验同步与运行交接规范（给 GPU Runner Agent）

这份文档专门给负责把代码同步到 GPU 服务器（DevSpace / 远程 GPU 机器）、运行待跑实验、并将结果拉回本机的 **GPU Runner Agent** 使用。

---

## 1. 角色分工与边界

- **GPU Runner Agent 负责**：
  1. 只通过 `rsync` 把必需的代码目录传到 GPU 服务器；
  2. 在 GPU 服务器上按优先级运行实验并生成 `.json`、`.png` 和日志；
  3. 把产物按本文第 4 节的**标准目录契约**拉回本机 `/Users/chaowang/Develop/deep-learning/gpu_runs/<run_id>/`。
- **不要做**：
  - **不要**修改任何博客文章（`*/index.md`、`*/index.html`、`PLAN.md`、`_data/`）；
  - **不要**直接覆盖本机仓库的 `assets/`（先放进 `gpu_runs/<run_id>/assets/`，由主 Agent 审阅验收后合并）；
  - **不要**拉回大体积模型权重（`*.pt`、`*.pth`、`*.ckpt`、`*.npz`、`mv_exp/`）；
  - **不要**在本机执行 `git commit` 或 `git push`。

---

## 2. 最小同步方式（rsync）

只需要把 `code/` 同步到服务器（体积不到 1 MB），**不需要**传 `.git/`、`_site/` 或全部网页资产。

```bash
# 变量按实际服务器信息替换
LOCAL_REPO="/Users/chaowang/Develop/deep-learning"
REMOTE_HOST="<user>@<gpu-server>"
REMOTE_DIR="<remote_path>/dl-gpu-exp"

# 1) 上传代码到 GPU 服务器
rsync -avz --delete \
  --exclude '__pycache__' --exclude '*.pyc' --exclude 'ckpt/' --exclude 'data/' \
  "$LOCAL_REPO/code/" "$REMOTE_HOST:$REMOTE_DIR/code/"

# 服务器上需确保有空的 assets 目录供脚本写入（脚本默认按相对路径 ../../assets/<slug>/ 输出）
ssh "$REMOTE_HOST" "mkdir -p $REMOTE_DIR/assets/{nerf,3dgs,triplane,3dgen-overview} $REMOTE_DIR/logs $REMOTE_DIR/patches"
```

---

## 3. 待跑实验清单（按优先级）

> 建议先跑通 **P0（Task 1 → 2 → 3）**，三组完全自包含、不需要下载大模型权重；且 **Task 2 和 Task 3 复用 Task 1 生成的 `code/nerf/data/scene.pt`（Task 2 的 `compare` 还依赖 Task 1 训好的 NeRF checkpoint）**，务必按顺序执行。

### Task 1（P0）：NeRF（`code/nerf/`）

- **依赖**：PyTorch (CUDA)、numpy、matplotlib、PIL。
- **执行命令**（工作目录：`$REMOTE_DIR/code/nerf`）：
  ```bash
  python nerf_checks.py                          # 环境自检（几秒）
  python scene.py --res 100 --n-train 100        # 生成合成场景 data/scene.pt（几秒）
  python nerf.py all --preset gpu --device cuda  # 依次跑 full / no_pe / no_hier / no_viewdir
  python pe_fit.py --device cuda                 # 二维位置编码实验（约 1 分钟）
  python figs.py                                 # 画图（几秒）
  ```
- **预期耗时**：A100 级单卡约 1.5–3.5 小时（4–8 GB 显存）。若单个设置明显超 1 小时，可先用 `--steps 10000` 跑通看曲线，并在 `REPORT.md` 中如实注明实际步数。
- **必需产出**（位于 `$REMOTE_DIR/assets/nerf/`）：
  - `full.json`、`no_pe.json`、`no_hier.json`、`no_viewdir.json`、`pe_fit.json`
  - `renders.png`、`curves.png`、`ray_weights.png`、`pe_fit.png`
- **注意**：`ckpt/*.pt` 保留在服务器供 Task 2 的 `compare` 使用，**不要拉回本机**。

---

### Task 2（P0）：3D Gaussian Splatting（`code/gs/`）

- **前置**：依赖 Task 1 的 `code/nerf/data/scene.pt` 与 `code/nerf/ckpt/`。
- **额外依赖**：`pip install gsplat`（按 gsplat 1.x `rasterization` 接口编写；首次跑务必先用 `--steps 600` 冒烟确认接口兼容并触发一次增密）。
- **执行命令**（工作目录：`$REMOTE_DIR/code/gs`）：
  ```bash
  python gs_checks.py                                    # 环境自检（约 1 秒）
  python train_gs.py full --backend gsplat --device cuda --steps 600  # 冒烟验证接口
  python train_gs.py all --backend gsplat --device cuda  # full / no_densify / sh0 / random_init
  python train_gs.py full --backend torch --device cuda  # 纯 PyTorch 光栅化器对照
  python train_gs.py compare --device cuda               # 与 NeRF 渲染速度对比
  python figs.py results | tee ../../logs/3dgs_table.md  # 画图并保存打印出的 Markdown 表格
  ```
- **预期耗时**：gsplat 4 组约 20–40 分钟；PyTorch 后端约 10–30 分钟。
- **必需产出**（位于 `$REMOTE_DIR/assets/3dgs/`）：
  - `full.json`、`no_densify.json`、`sh0.json`、`random_init.json`、`full_torch.json`、`compare.json`
  - `renders.png`、`curves.png`
  - 日志 `logs/3dgs_table.md`（保留 `figs.py results` 打印的表格）。
- **容错**：如果 `gsplat` 编译/安装失败或 API 变更，可小幅修补 `train_gs.py`（把 diff 保存到 `patches/3dgs.patch`）；若实在无法装 `gsplat`，先跑完 `--backend torch` 并在 `REPORT.md` 说明原因。

---

### Task 3（P0）：显式与混合表示：体素 / 哈希网格 / Triplane（`code/grids/`）

- **前置**：复用 Task 1 的 `code/nerf/data/scene.pt`（若未生成则先执行 `(cd ../nerf && python scene.py --res 100 --n-train 100)`）。
- **执行命令**（工作目录：`$REMOTE_DIR/code/grids`）：
  ```bash
  python grids_checks.py               # 环境自检（约 1 秒）
  python train.py all --device cuda    # 6 组：mlp / voxel / hash / triplane / triplane_prod / hash_occ
  python fit2d.py --device cuda        # 2D 拟合对比（约 1–2 分钟）
  python figs.py                       # 画图（几秒）
  ```
- **预期耗时**：A100 级单卡 6 组约 1.5–3 小时（4–10 GB 显存）。若太慢可先用 `--steps 5000` 试跑并注明。
- **必需产出**（位于 `$REMOTE_DIR/assets/triplane/`）：
  - `mlp.json`、`voxel.json`、`hash.json`、`triplane.json`、`triplane_prod.json`、`hash_occ.json`、`fit2d.json`
  - `curves.png`、`renders.png`、`fit2d.png`

---

### Task 4（P1，按服务器网络情况可选）：三维生成多视角不一致（`code/3dgen/mv_inconsistency.py`）

- **前置**：需要能够克隆 [TencentARC/InstantMesh](https://github.com/TencentARC/InstantMesh) 并从 HuggingFace 下载 Zero123++ 与 InstantMesh-large 权重（约 24GB 显存单卡足够）。若服务器断外网，跳过此任务并在 `MANIFEST.json` 标为 `"skipped"`。
- **执行命令**（工作目录：InstantMesh 仓库根目录）：
  ```bash
  # 先 1 张图 × 2 种子冒烟验证接口
  python $REMOTE_DIR/code/3dgen/mv_inconsistency.py gen --inputs examples --seeds 0 1 --max-images 1
  # 通过后跑全量
  python $REMOTE_DIR/code/3dgen/mv_inconsistency.py gen --inputs examples --seeds 0 1 2 3
  python $REMOTE_DIR/code/3dgen/mv_inconsistency.py recon
  python $REMOTE_DIR/code/3dgen/mv_inconsistency.py summary
  FIG_LANG=en python $REMOTE_DIR/code/3dgen/mv_inconsistency.py summary
  ```
- **必需产出**（复制到 `$REMOTE_DIR/assets/3dgen-overview/`）：
  - `mv_inconsistency.json`、`mv_inconsistency.png`、`mv_inconsistency-en.png`
  - **不要拉回** `mv_exp/` 目录（含大量中间网格和图）。

---

### Task 5（P2，可选）：英文版需要重训权重的 `*-en.png` 实验图

详见本仓库 `PLAN.md` 末尾表格（`vae`、`gan`、`flow`、`score`、`vitclip`、`dit`、`consistency`）。如果时间充裕顺手跑了：
- 只把新生成的 **`*-en.png`** 放进 `gpu_runs/<run_id>/assets/<slug>/`；
- **不要**把重跑覆盖掉的 `.json` 或中文 `.png` 放进拉回清单（中文版文章数字以现有仓库 `.json` 为准）。

---

## 4. 标准化输出契约（拉回本机的目录结构）

请把服务器上的产物用 `rsync` 拉回到本机 `/Users/chaowang/Develop/deep-learning/gpu_runs/<YYYYMMDD-HHMM>/`（例如 `gpu_runs/20261202-1800/`）：

```text
gpu_runs/<run_id>/
├── MANIFEST.json          # 【必需】机器可读元数据（格式见下）
├── REPORT.md              # 【必需】简明总结（硬件、各任务关键指标、异常/改动的参数或代码）
├── patches/               # 【如有代码修补】存放对 code/ 所做的 .patch 或修改后的 .py 文件
├── logs/                  # 每个任务的运行日志（如 nerf.log, 3dgs.log, 3dgs_table.md, triplane.log）
└── assets/
    ├── nerf/              # 仅 *.json 和 *.png
    ├── 3dgs/              # 仅 *.json 和 *.png
    ├── triplane/          # 仅 *.json 和 *.png
    └── 3dgen-overview/    # 仅 mv_inconsistency.{json,png} 与 mv_inconsistency-en.png
```

### `MANIFEST.json` 规范格式

```json
{
  "run_id": "20261202-1800",
  "gpu": "NVIDIA A100-SXM4-80GB",
  "gpu_count": 1,
  "cuda": "12.4",
  "pytorch": "2.5.1",
  "tasks": {
    "nerf": {
      "status": "success",
      "duration_sec": 5420,
      "commands": [
        "python scene.py --res 100 --n-train 100",
        "python nerf.py all --preset gpu --device cuda",
        "python pe_fit.py --device cuda",
        "python figs.py"
      ],
      "modified_params": [],
      "outputs": [
        "assets/nerf/full.json",
        "assets/nerf/renders.png"
      ]
    },
    "3dgs": { "status": "success", "duration_sec": 1800, "commands": [], "modified_params": [], "outputs": [] },
    "triplane": { "status": "success", "duration_sec": 4900, "commands": [], "modified_params": [], "outputs": [] },
    "3dgen-overview": { "status": "skipped", "reason": "no huggingface network access" }
  }
}
```

### `REPORT.md` 必须包含的 4 项

1. **实际运行环境**：GPU 型号、显存、PyTorch / CUDA / gsplat 版本。
2. **每个任务的关键实测数字**：总耗时、单步耗时、核心指标（PSNR / 深度误差 / 渲染 FPS / 高斯数等）。
3. **代码或超参改动说明**：如果为了兼容环境或控制时间改了任何代码/步数/阈值（如 3DGS 的增密梯度阈值），必须逐条写清“改了哪行、为什么改”，并把补丁放进 `patches/`。
4. **肉眼或数值异常提示**：如某张图全黑、PSNR 异常低、NeRF `ray_weights.png` 选的像素没打到球体表面等，方便主 Agent 审图后决定是否微调 `figs.py` 重画。

---

## 5. 拉回本机的参考命令

```bash
RUN_ID=$(date +%Y%m%d-%H%M)
OUT_DIR="$LOCAL_REPO/gpu_runs/$RUN_ID"
mkdir -p "$OUT_DIR"

rsync -avz \
  --include '*/' \
  --include '*.json' --include '*.png' --include '*.md' --include '*.log' --include '*.patch' --include '*.py' \
  --exclude '*' \
  "$REMOTE_HOST:$REMOTE_DIR/assets/" "$OUT_DIR/assets/"

rsync -avz "$REMOTE_HOST:$REMOTE_DIR/logs/" "$OUT_DIR/logs/"
rsync -avz "$REMOTE_HOST:$REMOTE_DIR/patches/" "$OUT_DIR/patches/"
```

完成后只需告知用户或主 Agent：`gpu_runs/<run_id>/` 已就绪。主 Agent 会读取 `MANIFEST.json`、`REPORT.md`、逐张目视检查 `assets/*/*.png`，将通过验收的文件合并进仓库的 `assets/` 和 `code/`，并按 `PLAN.md` 的清单更新对应文章的正文、表格与结论。
