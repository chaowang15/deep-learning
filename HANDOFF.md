# 交接说明（2026-12-01）

给接手的 agent：先读这一份，再读 `README.md` 的“写作规范”（尤其“文章骨架”）和 `TRANSLATION.md` 的开头。仓库 `/Users/chaowang/Develop/deep-learning`，远程 `main` 是准的。

## 和作者合作的习惯

- 用中文回答。
- **不要每改一点就推送**：攒够一批改进再推，作者要逐次批准推送。作者明确让推时才推。
- 本机是日常用的 MacBook：**不跑训练和重计算**，只允许几秒钟的 CPU 小例子；GPU 实验写进 `PLAN.md` 的“GPU 待跑实验”。`/Users/chaowang/Develop/venv_aas` 只读使用（有 torch），不要往里装包。
- 写作内容只用公开论文和代码，不读本机 `agent-workspace` 里的内部笔记。
- 子 agent 不推送；主 agent 审阅、合并后推送。子 agent 用 git worktree（`/Users/chaowang/Develop/dl-wt-<名字>`）和独立分支，跑完删掉 worktree 和分支。
- 作者在意 token 消耗：子 agent 用 Sonnet Medium（`claude-sonnet-5-5-medium`）做机械性的重组 / 翻译，质量已验证可以；主 agent 少读大块内容（用 `rg` 看标题和需要的几行，不整段读 SVG）。
- 作者自己当年手写的“出发点 / 回顾”章节（VAE 的 latent 空白、GAN 的两人博弈、Transformer 的 RNN 回顾、DDIM 的“DDPM 为什么慢”）要保持原流程；可以改错、往里补解释，但不另起一章、不大面积改写。

## 已完成：全站 37 篇文章都改成了新骨架（2026-12-01）

新骨架见 `README.md`“文章骨架”：`0. 全文路线`（下面 `### 前置知识`）→ `1. 背景`（从问题出发的科普式导读）→ `2. 符号约定` → 正文；手算例子放在它验证的结论之后，最小代码放在实现一节开头。参考型的 math-foundation、nn-basics 只做了最小挪动。

以后新写的文章直接按新骨架写。如果某篇文章还要整体重编号，下面的流程仍然适用。

### 重编号的流程（改骨架时跑了 11 批）

1. 先给当前站点拍快照（修链要用旧锚点）：
   `J=$(ls -d /opt/homebrew/lib/ruby/gems/*/bin | head -1)/jekyll; $J build -q -d /tmp/site_old`
2. 每篇开一个 worktree 和分支，派一个子 agent（Sonnet Medium，后台运行，一次 3 个左右）。任务说明在 `code/tools/skeleton_task.md`，提示词只需写：
   “先读 `code/tools/skeleton_task.md` 并严格遵守。slug `<slug>`，worktree `<路径>`（分支 `<分支>`）。”再加一两句这篇的特点（有没有作者写的出发点章节、原背景是不是本身就是导读、有没有交互组件）。
3. 子 agent 回来后：抽查第 1 章新写的段落；作者手写的章节要核对原文段落是否保留。
4. 全部合并到 main 后，每篇**只跑一次**：
   `python3 code/tools/remap_section_links.py /tmp/site_old <slug> /tmp/skeleton_map_<slug>.json`
   然后 build → `git diff --name-only | rg 'index.md$' | rg -v '^glossary/' | xargs python3 code/tools/resolve_section_links.py <site>` → build → `python3 code/tools/build_glossary.py <site>` → build → `python3 code/tools/linkcheck.py <site>`（必须没有失效链接），每篇再跑 `check_translation.py <slug>`、`check_first_mentions.py <slug>`。
   跑 remap 前检查映射值都是纯节号（子 agent 偶尔写成“6.1/手算一遍”）。remap 只扫 `*/index.md`，手写的 `.html` 页（如 `muse-realtime-avatar/index.html`）里的旧锚点靠 linkcheck 发现、手动改。
5. 有交互组件（`data-viz`）的文章，组件 JS（`assets/viz/*.js`）里按节号找章节，编号变了要改（transformer.js 已改过）。
6. 提交、删 worktree 和分支；攒够一批再推送。

## 其他进行中 / 待办

- **英文版翻译**：已上线 17 / 39 篇。下一批是第 5 批（lora、controlnet、t2i-adapter、ip-adapter、consistency-models），由作者用轻量 agent 翻译、主 agent 审阅，流程见 `TRANSLATION.md`。这些文章都已改成新骨架，可以开始翻译。
- **三维生成系列**（新分类“三维生成”，规划在 `PLAN.md` 和 `_notes/3d-generation-survey.md`）：第 1 篇 3dgen-overview、第 2 篇 3dgen-mesh（《从 mesh 到训练数据，再从场回到 mesh》，2026-12-02）、第 3 篇 3dgen-vecset、第 4 篇 3dgen-sparse、第 5 篇上 3dgen-texture-mv、第 5 篇下 3dgen-pbr（2026-12-02）已上线；第 6 篇 3dgen-assets（《可用资产：自回归 mesh、部件拆分和自动绑定》）和基础篇 uv-texture（《UV 和贴图》，放在三维视觉系列 3d-basics 之后）2026-12-02 上线，系列完成。模型篇用统一的“模型卡”（输入、3D 表示、网络结构、训练数据、推理步骤、输出），不写大模型的代码。英文翻译暂停（作者 2026-12-02），新文章只写中文。第 4 篇按作者要求写成更一般的“稀疏体素路线：TRELLIS、TRELLIS.2 与相关工作”。
- **小问题（2026-12-02 已清完本机可做项）**：手机端横向溢出、6 张画错的旧图（7 张 PNG）、全站术语漏链与误报、合并“快速生成”分类、拆分 `gpt2-backprop/` 均已完成；剩下 `PLAN.md` 里的 4 组 GPU 待跑实验（已同步为新节号）、英文版翻译与英文图（已暂停）、少量第三方课件截图风格重画和来源待确认图。

## 工具

- `code/tools/resolve_section_links.py`：把 `#sec-N` 占位换成真实锚点。
- `code/tools/remap_section_links.py`：文章重编号后，修其他文章和术语表指过来的链接（每次只跑一次）。
- `code/tools/en_links.py`：英文页里指向还没翻译的文章的链接改指中文页，翻译后再改回来。
- `code/tools/check_translation.py`、`check_first_mentions.py`、`build_glossary.py`、`linkcheck.py`。
- 推送时如果卡住，多半是在等作者批准钥匙串，等一下或请作者在终端里推。
