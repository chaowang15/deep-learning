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
ssh "$REMOTE_HOST" "mkdir -p $REMOTE_DIR/assets/ip-adapter $REMOTE_DIR/logs $REMOTE_DIR/patches"
```

---

## 3. 待跑实验清单（按优先级）

> **进度说明（2026-12-03）**：**全部 P0 GPU 任务已清零！** NeRF、3DGS（含 `aliasing` 超采样对照）、Triplane、IP-Adapter（解耦 Cross-Attention 对比）均已完成、通过主 Agent 验收并合入仓库；原 Task 4（InstantMesh）已取消。当前仅保留 P2 暂缓/可选任务（早期英文版实验图重跑），暂无紧急待跑任务。

### ~~Task 1–3（已完成）~~：NeRF / 3DGS（含 aliasing）/ Triplane

- 已完成并合入仓库，**无需重跑**。

---

### ~~Task 4（已取消）~~：三维生成多视角不一致（InstantMesh）

- 仅涉及外部预训练模型（Zero123++ / InstantMesh-large）推理，不涉及自训对比，已决定不跑，**跳过即可**。

---

### ~~Task 4B（已完成）~~：IP-Adapter 解耦 Cross-Attention 对比实验（`code/adapters/ip_adapter.py`）

- 已在单张 A100-SXM4-80GB 上跑完（含 `ip_adapter.py`、3 张纯英文图与中英文第 8 节回填），通过验收并合入仓库，**无需重跑**。

---

### Task 5（P2，暂缓 / 可选）：早期英文版实验图重跑（CPU 量级，DevSpace < 1 小时）

详见本仓库 `PLAN.md` 末尾表格（`vae`、`gan`、`flow`、`score`、`vitclip`、`dit`、`consistency`）。这批均为 CPU 量级实验，不需要 GPU；当前英文翻译整体暂缓，仅在时间充裕或主线空闲时按以下约定执行：
- **权重改存 `ckpt/`**：不要再存 `/tmp`，改为保存到各实验目录的 `ckpt/`（`*.pt` 已在 `.gitignore` 里），并尽量让画图脚本只读 `.json` 和 `ckpt/`、不重写 `.json`；
- **只拉回纯英文图**：统一用 `FIG_LANG=en` 输出纯英文标签图（不受 Linux CJK 字体缺上标/负号影响）；若脚本重写了 `.json`，拉回时只保留 `*-en.png`、还原 `.json`，并在 `REPORT.md` 中标注图上数字与旧 `.json` 是否有肉眼可见差异（供主 Agent 决定是接受细微差异，还是中英文统一换新图并更新正文）。

---

## 4. 标准化输出契约（拉回本机的目录结构）

请把服务器上的产物用 `rsync` 拉回到本机 `/Users/chaowang/Develop/deep-learning/gpu_runs/<YYYYMMDD-HHMM>/`（例如 `gpu_runs/20261202-1800/`）：

```text
gpu_runs/<run_id>/
├── MANIFEST.json          # 【必需】机器可读元数据（格式见下）
├── REPORT.md              # 【必需】简明总结（硬件、各任务关键指标、异常/改动的参数或代码）
├── patches/               # 【必需/如有】存放新建的 ip_adapter.py 或对既有脚本的 .patch
├── logs/                  # 每个任务的运行日志（如 3dgen_mv.log, ip_adapter.log）
└── assets/
    ├── 3dgen-overview/    # mv_inconsistency.json 与 mv_inconsistency-en.png
    └── ip-adapter/        # ip_adapter_results.json、ip_adapter_lambda_sweep.png、ip_adapter_samples.png
```

### `MANIFEST.json` 规范格式

```json
{
  "run_id": "20261203-1500",
  "gpu": "NVIDIA A100-SXM4-80GB",
  "gpu_count": 1,
  "cuda": "12.4",
  "pytorch": "2.5.1",
  "tasks": {
    "3dgen-overview": {
      "status": "success",
      "duration_sec": 1200,
      "commands": [
        "python $REMOTE_DIR/code/3dgen/mv_inconsistency.py gen --inputs examples --seeds 0 1 2 3",
        "python $REMOTE_DIR/code/3dgen/mv_inconsistency.py recon",
        "FIG_LANG=en python $REMOTE_DIR/code/3dgen/mv_inconsistency.py summary"
      ],
      "modified_params": [],
      "outputs": [
        "assets/3dgen-overview/mv_inconsistency.json",
        "assets/3dgen-overview/mv_inconsistency-en.png"
      ]
    },
    "ip-adapter": {
      "status": "success",
      "duration_sec": 420,
      "commands": [
        "python code/adapters/ip_adapter.py --device cuda"
      ],
      "modified_params": [],
      "outputs": [
        "assets/ip-adapter/ip_adapter_results.json",
        "assets/ip-adapter/ip_adapter_lambda_sweep.png",
        "assets/ip-adapter/ip_adapter_samples.png",
        "patches/ip_adapter.py"
      ]
    }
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
