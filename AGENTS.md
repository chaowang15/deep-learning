# Deep Learning Blog — Agent 协作与交接总览（`AGENTS.md`）

这份文档面向接手 `/Users/chaowang/Develop/deep-learning` 的新主 Agent，浓缩了仓库全景、硬性协作铁律、常用命令与当前工作阶段。新对话启动后请先通读本文件。

---

## 1. 仓库全景与当前状态（截至 2026-12-03）

- **仓库路径**：`/Users/chaowang/Develop/deep-learning`（分支 `main`，远端 `origin/main` 已同步）
- **在线站点**：Jekyll 静态站（`baseurl: "/deep-learning"`），12 大分类、**57 篇公开中文文章**（含 25 篇英文版，英文翻译当前整体暂缓），全站 `linkcheck` **0 坏链**。
- **分类结构**（定义在 `_data/series.yml`）：
  1. 专题指南（`path-realtime-avatar`）
  2. 基础（`math-foundation`, `nn-basics`, `glossary`）
  3. 经典生成模型（`generative-models`, `generative-models-1-vae`, `generative-models-2-gan`）
  4. 扩散模型核心（`diffusion-study`, `ddpm-from-scratch`, `ddim`, `flow-matching`, `score-sde`, `consistency-models`, `metrics`，以及私密 `radar/rad/`）
  5. Transformer（`transformer-study`, `vit-clip`）
  6. Latent 扩散与主干网络（`latent-diffusion`, `stable-diffusion`, `dit`）
  7. 微调与控制（`lora`, `controlnet`, `t2i-adapter`, `ip-adapter`）
  8. LLM（`llm-basics`, `gpt2-from-scratch`, `gpt2-backprop`, `gpt2-to-llama`, `sft-dpo`, `grpo`, `moe`, `llava`）
  9. 三维视觉（`3d-basics`, `uv-texture`, `3d-animation`, `nerf`, `3dgs`, `triplane`）
  10. 三维生成（`3dgen-overview`, `3dgen-mesh`, `3dgen-vecset`, `3dgen-sparse`, `3dgen-texture-mv`, `3dgen-pbr`, `3dgen-assets`）
  11. 工程专题（`large-scale-training`, `efficient-inference`）
  12. 视频与数字人（`video-diffusion-basics`, `video-dit-vae`, `fast-video-diffusion`, `talking-head-basics`, `muse-realtime-avatar`, `realtime-avatar-open-arch`, `streaming-avatar-from-scratch`, `video-distillation-from-scratch`, `audio-driven-lipsync`, `personal-avatar-finetuning`, `avatar-data-and-finetune-pipeline`, `upper-body-hand-avatar`, `realtime-avatar-system`）；放在最后，因为它依赖 LLM 一类的 RoPE / KV Cache、三维视觉和工程专题
- **重要里程碑已完成**：
  - 全部 P0 GPU 实验（NeRF、3DGS 含 `aliasing` 超采样对照、Triplane、IP-Adapter 解耦 vs 拼接）均已跑完、验收并回填进文章（`GPU_RUNNER_HANDOFF.md` 已清零 P0）；
  - `fast-video-diffusion`、`efficient-inference`、`large-scale-training`、`gpt2-backprop` 及 3D 架构 SVG 已完成补强；
  - `muse-realtime-avatar` 已无损转为标准 Markdown；全站早期旧图/CS231n 截图/来源未确认图已全部替换为本站统一无衬线 SVG。

---

## 2. 必须严格遵守的协作铁律

1. **全程中文交流**：与用户的所有对话与中文技术文章均使用清晰、专业、克制的中文。
2. **公开博客保持中立客观视角**：公开文章正文严禁暴露私人需求、私人电脑配置（如“本机没有 GPU”、“我的笔记本”等）或内部待办口吻（如“见 `PLAN.md`”、“实验结果待补”）。
3. **本机硬件与 Python 环境红线**：
   - 本机为日常 MacBook，**绝不跑重训练**；只允许跑几秒到十余秒的 CPU 轻量验证/画图脚本。
   - Python 解释器固定使用 `/Users/chaowang/Develop/venv_aas/bin/python`，**只读使用，不要 `pip install` 装包**。
   - 需要 GPU 训练的实验统一写进 `GPU_RUNNER_HANDOFF.md` 交给远程 GPU Runner Agent 执行。
4. **纯英文数据图规范**：
   - 所有新生成/重画的实验数据 PNG 图（300 dpi）**一律使用纯英文标签**（标题、坐标轴、图例、注释均英文），由正文下方的中文 `<figcaption>` 负责中文解释（方便未来英文版直接复用，也避免 Linux CJK 字体缺负号/上标问题）。
   - 生成 PNG 后务必用 `Read` 工具目视检查，确认无文字重叠、无裁切。
5. **内联 SVG 规范**：
   - 统一使用无衬线字体 `-apple-system,"PingFang SC","Helvetica Neue",sans-serif` 并设置 `stroke:none`，**禁止手写体**；
   - 配色与全站保持一致：浅蓝 `#e6eef6/#2f5d8a`、暖橙 `#f8ece0/#b5651d`、浅绿 `#e5f1e7/#3f7a4f`、浅紫 `#efe8f6/#6a4c93`；
   - 确保框宽充足、文字不溢出、箭头不穿字。
6. **严禁公开正文出现指向本仓库的 GitHub 源码超链接**：
   - 代码整齐放在 `code/` 目录下，但所有公开文章（含中英文版）正文**严禁出现 `https://github.com/chaowang15/deep-learning/...` 可点击超链**，仅留行内文件名文字（如 `` `code/adapters/ip_adapter.py` ``）。第三方开源项目的 GitHub 链接正常保留。
7. **不破坏既有锚点 & Git 推送前先确认**：
   - 修改已有文章时尽量保留原有标题与 `#...` 锚点；若顺延节号，必须跑 `linkcheck` 同步更新全站引用。
   - 每次修改完成后，可按批 `git commit` 到本地 `main`，但 **`git push` 前务必先请用户确认**。
   - 若工作区出现外部进程/GPU Runner 写入的未提交文件，**绝不擅自回滚或覆盖**。
8. **英文翻译策略**：
   - 用户最终目标是全站中英双语，但**当前阶段暂停英文翻译**，无需主动翻译新英文页。
9. **文章更新时间字段（`updated`）**：
   - 每次修改任何文章内容时，同步在 front matter 中写入或更新 `updated: YYYY-MM-DD HH:MM:SS -0800`（与 `date` 保持相同时间格式，避免 Liquid 排序时类型冲突），用于右侧栏「最近更新」panel 与文章顶部元信息栏追踪；主页列表卡片仍保持只显示创建时间 `date`。
10. **缩写首次出现写全称**：
   - 每篇文章中任何缩写（如 NLL、KL、MLE、VAE）第一次出现时，都要给出英文全称（必要时加中文释义），例如“NLL（negative log-likelihood，负对数似然）”。
11. **代码说明写进代码注释**：
   - 代码块的逐行解释直接以中文注释写进代码 block，不再使用单独的 `code-explain` 折叠说明块。
12. **不用折叠 callout**：
   - 推导、直觉、延伸说明不放进 `<details class="callout">` 折叠块（信息容易被忽略），也不另起一个独立的“推导”段落，而是直接写进它所解释的那部分文字里。
   - 并入后顺手整理附近排版。如果某部分因此变长、而它原本不是独立小节，就把它提升为独立的 `##` / `###` / `####` 小节，标题写具体关键词（如“三色纯色图的例子：独立像素与链式法则”），并重编后续编号、修好所有锚点。
   - 标题最多三层（`## 2`、`### 2.1`、`#### 2.1.1`）。第三层里面再分，用编号段落，不用第四层标题。
   - 一节里有并列或分步的几部分、且各自以加粗首句开头时，用编号区分：第一层用 **1.**、**2.**（写在加粗里，如 `**1. 模型 A：…。**`，避免被解析成 Markdown 列表）；里面再分用 **(1)**、**(2)**。
   - 自检题的“参考答案”折叠保留。
13. **前向引用要加链接**：正文提前用到后面章节才定义的概念时，在第一次提到的地方加“（见[第 X 节](#…)）”链接，即使那一节紧接在后面。

---

## 3. 私密论文雷达机制（`radar/`）

用户偶尔会丢来很新的论文（可能是未同行评审的 arXiv 预印本，也可能是已正式发表但暂时不想公开发布的文献），希望留档成网页但**对外公开网站 100% 不可见**：

- **存放位置**：`radar/<slug>/index.md`，并在 `_data/series.yml` 中挂到对应分类末尾（例如 `/radar/rad/` 挂在“扩散模型核心”下）。
- **隐身原理**：`_config.yml` 已排除 `radar`、`_config_private.yml`、`preview_private.sh`，因此 GitHub Pages 公开构建完全不生成 `radar/` 页面，首页也完全不显示。
- **本地专属网页预览**：运行 `./preview_private.sh`（底层为 `jekyll serve --config _config.yml,_config_private.yml --host 127.0.0.1 --port 4000 --livereload`），访问 `http://127.0.0.1:4000/deep-learning/` 即可看到含 `radar/` 的完整私密站点。
- **写作模板**（参照 `radar/rad/index.md`）：
  - 正常论文精读口径（要解决什么问题 → 核心 Idea + 1 张无衬线 SVG 流程图 → 方法与公式 → 实验数据与宣称结果 → 审慎待核查清单），**不自写新代码**；
  - 元信息中**如实标注论文实际发表状态**（已发表写明会议/期刊，预印本写明 arXiv 预印本）；
  - **文末固定加「个人简评」一节**：客观直白地评价**贡献含金量、方法靠谱度与结果可信度（有无水分/前提条件）、工程与研究可行性**。

---

## 4. 常用验证命令

```bash
# 1. 本地启动含 radar/ 的私密实时预览
./preview_private.sh

# 2. 全站构建 + 零坏链检查（每次改文章或锚点后必跑）
JEKYLL=$(ls -d /opt/homebrew/lib/ruby/gems/*/bin 2>/dev/null | head -1)/jekyll
"$JEKYLL" build --config _config.yml,_config_private.yml --destination /tmp/site_verify
python3 code/tools/linkcheck.py /tmp/site_verify

# 3. 核查公开构建确实不包含 radar/
"$JEKYLL" build --destination /tmp/site_pub
```

---

## 5. 当前新阶段的工作方式（精读答疑 + 按需回填）

用户接下来进入**逐篇精读已有文章**的阶段：
- 用户会就某篇文章里的数学推导、代码细节、实验现象随时提出小问题或深度追问——**直接由主 Agent 深度解答即可，不要过度拆 Sub-agent**（仅在需要并行修改多篇互不冲突文章时才考虑 Sub-agent）。
- 聊透某个细节后：
  - 若用户觉得只是个人解惑，聊完即可，不必硬塞进文章；
  - 若用户确认“这个点值得补进网页”，再以最自然、克制的方式融入对应文章的合适章节（必要时补 1 张无衬线 SVG 或几秒 CPU 验证脚本 + 纯英文图），跑完 `linkcheck` 确认无误后汇报并等用户确认推送。
