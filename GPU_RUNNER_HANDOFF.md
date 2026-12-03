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
ssh "$REMOTE_HOST" "mkdir -p $REMOTE_DIR/assets/{3dgen-overview,ip-adapter} $REMOTE_DIR/logs $REMOTE_DIR/patches"
```

---

## 3. 待跑实验清单（按优先级）

> **进度说明（2026-12-03）**：原 P0 三项（NeRF / 3DGS / Triplane，以及 3DGS 的 `aliasing` 超采样对照实验）均已完成、通过主 Agent 验收并提交合入仓库，**无需重跑**。当前有 **2 项待跑 P0 任务**：**Task 4（`3dgen-overview` InstantMesh 多视角不一致）** 与 **Task 4B（`ip-adapter` 解耦 Cross-Attention 对比，需由 GPU Runner 编写 `ip_adapter.py` 并运行）**。所有产出数据图请统一输出**纯英文标签**（`FIG_LANG=en`）。

### ~~Task 1–3（已完成）~~：NeRF / 3DGS（含 aliasing）/ Triplane

- 已完成并合入仓库，**无需重跑**。

---

### Task 4（P0）：三维生成多视角不一致（`code/3dgen/mv_inconsistency.py`）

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

### Task 4B（当前 P0，需由 GPU Runner Agent 编写脚本并运行）：IP-Adapter 解耦 Cross-Attention 对比实验（`code/adapters/ip_adapter.py`）

- **背景与目标**：本仓库 `code/adapters/` 已有 `lora.py`、`controlnet.py`、`t2i_adapter.py`，共用 `code/adapters/shared.py` 里的 FashionMNIST 28×28 条件扩散 Tiny U-Net 底座，唯独缺少 **`ip-adapter`** 的端到端实验代码与数据图。请 GPU Runner Agent 直接编写 `code/adapters/ip_adapter.py`（放到 `$REMOTE_DIR/code/adapters/ip_adapter.py`，并随 `patches/` 带回本机），在 GPU 上跑完对比实验并生成**纯英文标签**高清图。
- **架构与实验要求**：
  1. **参考图编码器**：用一个在 FashionMNIST 训练集上轻量预训练好的小型 CNN 分类/表征编码器（冻结参数，提取 128-d 全局向量，类比冻结 CLIP 图像编码器），再用一个线性 + LayerNorm 投影层映射为 **4 个图像 token**（`[B, 4, D]`）。
  2. **两种注入方式对照**：在 Tiny U-Net 的中层/上采样层加入 Cross-Attention（以类别 embedding 模拟文本 token，以 4 个图像 token 作为图像条件），实现并对比：
     - **Concat（拼接基线）**：把 4 个图像 token 拼到文本 token 后，共用同一套 `W_k, W_v` 与同一个 softmax；
     - **Decoupled（IP-Adapter 核心）**：共享 `Q`，为图像 token 单独新建一套 `W_k', W_v'` 与独立 softmax，输出按 `Attn_text + λ * Attn_img` 相加（只训练图像投影层与 `W_k', W_v'`，冻结 U-Net 主干）。
  3. **必须验证的断言**：`λ = 0.0` 时，Decoupled IP-Adapter 的前向输出与未挂载 adapter 的原模型输出最大绝对误差 `< 1e-6`。
  4. **定量评测与扫参**：
     - 对比 **Concat vs Decoupled** 在相同训练步数（例如 2000–4000 步）下的收敛曲线与参考图特征余弦相似度（Image Alignment，用冻结编码器度量）；
     - 在 Decoupled 模型上扫描推理强度 **`λ ∈ {0.0, 0.25, 0.5, 0.75, 1.0, 1.5}`**，同时测量：
       - **Reference Alignment**（生成图与参考图在冻结编码器特征空间的余弦相似度，应随 `λ` 上升）；
       - **Class/Text Adherence**（生成图被独立分类器判为目标文本类别的准确率，当参考图与目标类别不同时，应随 `λ` 过大而下降，直观体现“λ 太大就不听文本”的权衡）。
- **必需产出**（位于 `$REMOTE_DIR/assets/ip-adapter/`，全部 **纯英文标签**，300 dpi）：
  - `ip_adapter_results.json`（含 `zero_scale_max_diff`、Concat vs Decoupled 指标、各 `λ` 下的 Reference Alignment 与 Class Adherence 数值、GPU 型号与耗时）
  - `ip_adapter_lambda_sweep.png`（双曲线或 Pareto 散点图：横轴 `λ`，展示 Reference Alignment ↑ 与 Class Adherence ↓ 的权衡，并标出 Concat 基线点）
  - `ip_adapter_samples.png`（网格对比图：行 = 不同目标类别/参考图组合，列 = 参考图 + `λ = 0.0, 0.5, 1.0, 1.5` 的生成样本，纯英文列标题）
  - 脚本本身请保存一份到 `patches/ip_adapter.py`，方便主 Agent 审阅后合入 `code/adapters/ip_adapter.py`。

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
