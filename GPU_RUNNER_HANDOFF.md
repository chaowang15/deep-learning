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

> **进度说明（2026-12-03）**：原 P0 三项（NeRF / 3DGS / Triplane）已由 `20261202-1739`（2× A100-SXM4-80GB）跑完并全部回填进文章。当前**唯一待跑 P0 任务**是 **`3dgen-overview`（InstantMesh 多视角不一致性实验）**。所有产出数据图请统一输出**纯英文标签**（`FIG_LANG=en`）。

### ~~Task 1–3（已完成）~~：NeRF / 3DGS / Triplane

- 已于 `20261202-1739` 完成并合入仓库，**无需重跑**。

---

### Task 4（当前唯一 P0）：三维生成多视角不一致（`code/3dgen/mv_inconsistency.py`）

- **前置**：需要能够克隆 [TencentARC/InstantMesh](https://github.com/TencentARC/InstantMesh) 并从 HuggingFace 下载 Zero123++ 与 InstantMesh-large 权重（单卡 24 GB 显存足够；Zero123++ fp16 约 8–10 GB，InstantMesh large 重建约 10–16 GB，两阶段分开跑）。
- **执行命令**（工作目录：InstantMesh 仓库根目录）：
  ```bash
  # 先 1 张图 × 2 种子冒烟验证接口
  python $REMOTE_DIR/code/3dgen/mv_inconsistency.py gen --inputs examples --seeds 0 1 --max-images 1
  # 通过后跑全量（8 张图 × 4 种子，预计 15–30 分钟）
  python $REMOTE_DIR/code/3dgen/mv_inconsistency.py gen --inputs examples --seeds 0 1 2 3
  python $REMOTE_DIR/code/3dgen/mv_inconsistency.py recon
  FIG_LANG=en python $REMOTE_DIR/code/3dgen/mv_inconsistency.py summary
  ```
- **必需产出**（复制到 `$REMOTE_DIR/assets/3dgen-overview/`）：
  - `mv_inconsistency.json`、`mv_inconsistency-en.png`（纯英文标签图；如脚本同时写出 `mv_inconsistency.png` 也可一并拉回）
  - **不要拉回** `mv_exp/` 目录（含大量中间网格和图）。
- **容错**：如果 `InstantMesh` 上游接口有变动导致脚本报错，允许小幅修补 `mv_inconsistency.py` 并把 diff 放进 `patches/3dgen_mv.patch`；如果 `forward_geometry` 渲染朝向与 Zero123++ 视角顺序对不上（mask IoU 普遍极低），请在 `REPORT.md` 里注明。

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
