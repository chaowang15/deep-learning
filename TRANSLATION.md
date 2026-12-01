# 英文版翻译规范

不发布到网站（`_config.yml` 里 exclude）。翻译 agent 每次开工前先读完本文件。

## 分工

- **翻译 agent**（轻量模型）：按批次把中文文章翻成英文，只新建 `en/<slug>/index.md`，按本文件的规则处理格式、链接和图里的文字，做完一篇提交一篇，每批结束在本文件末尾的“批次记录”里写问题清单。
- **主 agent**（校对）：审校译文、统一术语和风格、解析链接（`#sec-N`）、修 SVG 排版、生成英文版的 matplotlib 图、做全站检查、合并上线。

中文是唯一的源稿。翻译时发现中文原文有错误，不要在译文里自行改正，照原意翻译，并写进问题清单。

## 网站结构（已经做好，不用改）

- 英文页放在 `en/<slug>/index.md`，网址是 `/deep-learning/en/<slug>/`，`<slug>` 和中文页相同。
- 右上角的 EN / 中文按钮自动在两种语言之间切换。英文首页 `/en/` 按 `_data/series.yml` 的顺序排列；还没翻译的文章会链接到中文原文，并标上“Chinese”。
- 界面文字在 `_data/i18n.yml`，分类名在 `_data/series.yml` 的 `name_en` / `desc_en`。这些都已经翻好。
- 翻译 agent **只能新建或修改 `en/` 下的文件、本文件，以及按“画图代码的英文版”修改 `code/` 下的画图脚本**；不要改中文文章、`_data/`、`_includes/`、`_layouts/`、`assets/`、`code/` 里的其他东西。

## Front matter

复制中文页的 front matter，按下面逐项处理：

| 字段 | 处理 |
|---|---|
| `layout` | 不变（`note`） |
| `lang` | 新增一行 `lang: en`（必须有） |
| `title` | 用下面“文章标题和简称”表里的英文标题 |
| `description`、`keywords` | 已经是英文的保持不变；是中文的翻成英文 |
| `summary` | 翻成英文（首页卡片上显示），一两句话，不超过 60 个英文词左右 |
| `date`、`tags` | 不变 |
| 其他字段 | 不变 |

## 翻译原则

- **完整、忠实**：逐段翻译，不删减、不概括、不增加内容。可以调整语序，让英文读起来自然，但每一个论点、数字、例子、限制条件都要保留。
- **风格**：技术博客，面向初学者，清楚、直接、句子不要太长。美式拼写。可以用 “we” 带读者推导（“we can rewrite…”），不要用口语和夸张的词。标题用 sentence case（只有第一个词和专有名词大写）。
- **术语**：以 `_data/glossary.yml` 里每个术语的 `en` 字段为准（例如“透射率”→ transmittance，“蒙皮权重”→ skin weights）。中文原文里本来就是英文的词（latent、token、prompt、batch 等）原样保留。下面的“常用说法”表优先。
- **中文特有的内容**：中文里给英文术语加的中文注释（如“latent（隐变量）”）直接写英文术语；专门解释中文译名的句子按意思改写或省略，并在问题清单里记一笔。
- **排版**：英文用直引号 `"…"`（kramdown 会自动转成弯引号）；不要保留中文标点；中文的“、”按英文习惯改成逗号或 and；全角括号改成半角括号并加空格。

## 结构必须和中文完全一致

用 `code/tools/check_translation.py` 检查（见下面“检查”）。具体是：

- **标题**：层级和编号完全一样（`## 3. …`、`### 3.2 …`），只翻文字。没有编号的标题（如“背景”下的小标题）也一一对应。
- **公式**：`$$…$$` 里的内容原样复制，不改一个字符。唯一的例外是公式里 `\text{中文}` 的中文要翻译。
- **代码块**：代码原样复制，只翻译注释和字符串里的中文（如 `print("误差", err)` → `print("error", err)`）。翻译后每行不超过约 95 个字符，太长就把注释挪到上一行。
- **图、表、折叠块**：`<figure>`、表格、`<details>` 的数量和顺序不变。表格里的文字要翻。
- **锚点**：`<span id="eq-n">`、`<a id="ref-n">` 原样保留。

## 链接

- **本文内部的章节链接**：写成 `[Section 4.2](#sec-4.2)`，用中文链接文字里的节号（中文写“第 4.2 节”就是 `sec-4.2`），不要自己拼英文锚点。主 agent 构建后用 `code/tools/resolve_section_links.py` 统一换成真实锚点。
- **指向其他文章的链接**：一律写成英文页地址加节号占位，例如中文的 `[DDPM 篇第 7 节](/deep-learning/ddpm-from-scratch/#7-采样反向过程)` 写成 `[the DDPM post, Section 7](/deep-learning/en/ddpm-from-scratch/#sec-7)`。不带节号的写成 `/deep-learning/en/<slug>/`。目标文章还没有英文版也照样这么写，主 agent 会处理（暂时指回中文版）。
- **公式和参考文献**：`[式 (3)](#eq-3)` → `[Eq. (3)](#eq-3)`；`[[2]](#ref-2)` 不变。
- **链接文字**：文章用下表的简称，例如 “the DDPM post”“the NeRF post, Section 3.2”。句首大写 “The DDPM post…”。“（见[…]）”这类插入语写成 “(see [the DDPM post, Section 7](…))”。
- **外部链接、图片地址**：不变。术语表链接 `/deep-learning/glossary/` 改成 `/deep-learning/en/glossary/`。

## 图

- **内联 SVG**：把 `<text>`、`<tspan>`、`aria-label`、`<title>` 里的中文全部翻成英文，图形坐标不要动。英文通常更长，按这个顺序处理放不下的文字：先换更短的说法（缩写、去掉冗词），再把一行拆成两个 `<tspan>`（`x` 相同，`dy="1.2em"`），最后才适当调小这一处的 `font-size`（不小于原来的 85%）。还是放不下的，保留你的最佳版本，并在问题清单里写明“SVG 第几张、哪段文字放不下”。
- **`<figcaption>`、`alt`**：翻译。
- **图片文件（PNG/GIF）**：`src` 不变。如果你从上下文判断图里有中文（例如 matplotlib 生成的实验图，文件在 `assets/<slug>/` 下且有对应的画图脚本），在问题清单里列出文件名，主 agent 会生成英文版并替换。
- **交互组件** `<div class="viz" data-viz="…">`：标记和属性原样保留，只翻译里面 `<p class="viz-fallback">` 的文字和外面的 `figcaption`。组件本身暂时还是中文，不用管。

## 骨架和常用说法

| 中文 | English |
|---|---|
| 参考资料 | References |
| 背景 | Background |
| 前置知识 | Prerequisites |
| 数值示例 / 手算例子 | Worked example |
| 一个可以运行的最小例子 | A minimal runnable example |
| 0. 全文路线 | 0. Roadmap |
| 1. 符号约定 | 1. Notation |
| 总结 | Summary |
| 自检 | Self-check |
| 参考答案（`<summary>`） | Answers |
| 要点回顾 | Key takeaways |
| 易错点 | Pitfalls |
| 代码检查 | Code checks |
| 实验 | Experiments |
| 后续发展 / 之后的发展 | Further developments |
| 表头“节 / 内容 / 要点” | Section / Content / Key points |
| 表头“公式符号 / 含义 / 代码变量 / shape” | Symbol / Meaning / Code variable / Shape |
| 主论文 | Main paper |
| 本文 | this post |
| 本系列 | this series |
| 第 N 节 | Section N |
| 式 (n) | Eq. (n) |
| 图源 | Source |
| 实验结果待补 | Results pending |
| 正文中用 [n] 标注具体出处 | Specific sources are cited in the text as [n] |

## 文章标题和简称

`title` 用“英文标题”；链接文字里提到别的文章时用“简称”。

| slug | 英文标题 | 简称 |
|---|---|---|
| math-foundation | Math foundations for deep learning | the math foundations post |
| nn-basics | Neural network basics: from MLPs to U-Net | the neural network basics post |
| glossary | Glossary: terms used across this site | the glossary |
| generative-models | Generative models: a taxonomy, autoregressive models and autoencoders | the generative models overview |
| generative-models-1-vae | VAE and VQ-VAE: from derivation to implementation | the VAE post |
| generative-models-2-gan | GAN: theory, derivation and implementation | the GAN post |
| diffusion-study | Diffusion models from first principles: forward noising, reverse denoising and the ELBO | the diffusion principles post |
| ddpm-from-scratch | DDPM from scratch: from equations to code | the DDPM post |
| ddim | DDIM: why it can skip steps, and how to implement it | the DDIM post |
| flow-matching | Flow matching and rectified flow: from velocity fields to SD3 | the flow matching post |
| score-sde | Score-based generative models and SDEs: one framework for DDPM, DDIM and flow matching | the score SDE post |
| metrics | Evaluating generative models: FID, IS, precision and recall | the evaluation metrics post |
| transformer-study | Transformer: from seq2seq and attention to the full architecture | the Transformer post |
| vit-clip | ViT and CLIP: images as tokens, and vision supervised by text | the ViT and CLIP post |
| latent-diffusion | Latent diffusion (LDM): moving diffusion into a latent space | the LDM post |
| stable-diffusion | Stable Diffusion, module by module: from prompt to image | the Stable Diffusion post |
| dit | DiT: Transformers as the backbone of diffusion models | the DiT post |
| lora | LoRA: fine-tuning large models with low-rank updates | the LoRA post |
| controlnet | ControlNet: adding spatial control to diffusion models | the ControlNet post |
| t2i-adapter | T2I-Adapter: controlling diffusion models with a small adapter | the T2I-Adapter post |
| ip-adapter | IP-Adapter: images as prompts for diffusion models | the IP-Adapter post |
| consistency-models | Consistency models: from the probability flow ODE to one- and two-step generation | the consistency models post |
| fast-video-diffusion | Real-time video diffusion: DMD, Self-Forcing and inference acceleration | the real-time video diffusion post |
| muse-realtime-avatar | Meta Muse Realtime Avatar, explained | the Muse post |
| llm-basics | LLM basics: from next-token prediction to a chat assistant | the LLM basics post |
| gpt2-from-scratch | GPT-2 from scratch: building and training the 124M model module by module | the GPT-2 post |
| gpt2-to-llama | From GPT-2 to Llama: five architectural changes in modern LLMs | the Llama post |
| sft-dpo | Post-training in practice: SFT and DPO | the SFT and DPO post |
| grpo | Reinforcement learning for reasoning models: GRPO | the GRPO post |
| moe | Mixture of experts (MoE) | the MoE post |
| llava | Multimodal LLMs: LLaVA | the LLaVA post |
| 3d-basics | 3D basics: rotations, coordinate transforms and cameras | the 3D basics post |
| 3d-animation | 3D animation basics: skeletons, skinning, IK and retargeting | the 3D animation post |
| nerf | NeRF: neural radiance fields and volume rendering | the NeRF post |
| 3dgs | 3D Gaussian Splatting: real-time rendering of radiance fields with 3D Gaussians | the 3DGS post |
| triplane | Explicit and hybrid representations: voxels, hash grids and triplanes | the triplane post |
| large-scale-training | Large-scale training: from one GPU to many nodes | the large-scale training post |
| efficient-inference | Efficient inference: KV cache, FlashAttention and LLM serving | the efficient inference post |

## 第 1 批之后的补充

- **避免翻译腔**：第 1 批整体忠实准确，个别句子照搬了中文句式。翻完一节后通读一遍英文，把这类句子改成自然的说法：
  - “X 的特点是……” 不要写 “The characteristic of X is that…”，直接写 “X can …” / “What sets X apart is …”。
  - “RNN 能有效利用的上下文最短” 不要写 “an RNN can effectively use the shortest context”，写 “an RNN uses the shortest context effectively”。
  - 中文爱用的“进行……”“实现……”“对……做……”翻成具体动词，不要写 “perform …”“carry out …”。
- **例子要在英文里成立**：图或正文里用中文句子做例子（如“小猫 / 坐在 / 它 / 上面”）时，不要逐词翻，换成一个结构相同、英文通顺的例子（如 “kitten / sat / it / purred”），保证正文和图注里的说法仍然成立（这里是“it 最相关的是 kitten”），并在问题清单里注明换了例子。
- **多行 docstring** 里的中文照常翻译，检查脚本已经不再把它算成“改了代码”。
- **含中文的 matplotlib 图**：从第 2 批起，翻译 agent 负责改画图代码（见下面“画图代码的英文版”），但**不运行**；主 agent 审校时生成能在本机快速生成的英文图，需要训练的记进 `PLAN.md`，到 GPU 机器上再跑。
- **交互组件**（`assets/viz/*.js`）的界面文字由主 agent 统一做中英切换，翻译 agent 不用管。

## 画图代码的英文版

文章里由 `code/` 下的 Python 脚本生成、图里有中文的 PNG（标题、坐标轴、图例、`ax.text` 等），给它的画图脚本加中英文开关。只改代码，**不运行任何脚本**。

1. 找脚本：在 `code/` 里搜图片文件名（例如 `rg -l "vae_latent2d.png" code`）。搜不到的是外部图片，不用管。
2. 在脚本里（`FIG = …` 或输出目录定义的下面）加这段，和 `code/foundations/math_checks.py` 的写法完全一样；输出目录变量不叫 `FIG` 的，把 `os.path.join(FIG, …)` 换成那个变量：

   ```python
   # FIG_LANG=en writes English versions of the figures that have Chinese labels, as <name>-en.png.
   FIG_EN = os.environ.get("FIG_LANG") == "en"


   def tr(zh, en):
       return en if FIG_EN else zh


   def figpath(name):
       return os.path.join(FIG, name.replace(".png", "-en.png") if FIG_EN else name)
   ```

3. 图里每一处中文字符串改成 `tr("中文", "English")`（f-string 写成 `tr(f"…", f"…")`），保存这张图的那一行改成 `fig.savefig(figpath("xxx.png"))`。只改有中文的图，没有中文的图不要动。中文版的输出必须和原来完全一样。
4. 只做语法检查：`python3 -c "import ast; ast.parse(open('<脚本>').read())"`。
5. 英文文章里**先不要**改图片引用，仍然用原来的 `xxx.png`。在问题清单里列出：图片文件、脚本、你判断它是“只读已有结果就能画”（脚本里只读 `assets/` 或 `code/` 下的 `.json`/`.npz`）还是“需要训练或模型权重”（脚本里有训练循环、`torch.load` 读 checkpoint、或者这张图在训练脚本里顺带画出来）。
6. 提交时把脚本和英文文章分开提交：`git add code/<目录>/<脚本>` 单独一个 commit，信息写 `figs: FIG_LANG=en for <slug>`。

## 计算和工具

- 本机是日常用的 MacBook：**不要运行任何 Python 脚本、训练或实验代码**（`code/` 下的东西都不要跑）。可以运行的只有下面“检查”里的两条命令，都是几秒钟的轻量检查。
- 很长的文章（上千行）分几次写：先写 front matter 到某个 `##` 节为止，再用编辑工具分段追加，不要试图一次输出整篇。
- 先完整读一遍中文原文再动手，翻译时逐节对照。

## 检查（每篇翻完都要做）

```bash
cd <你的 worktree>
python3 code/tools/check_translation.py <slug>          # 结构对照，应输出 ok
J=$(ls -d /opt/homebrew/lib/ruby/gems/*/bin | head -1)/jekyll
$J build -q -d /tmp/site_en                              # 能构建、没有报错即可
```

`check_translation.py` 报的问题都要处理（标题编号、公式数、代码块、图、锚点、残留的中文、过长的代码行）。确实无法一致的（例如中文原文里有一个英文版不需要的结构），在问题清单里说明原因。

## 工作流程

1. 在仓库根目录建一个 worktree 和分支（每批一个），只在那里工作：

   ```bash
   cd /Users/chaowang/Develop/deep-learning
   git worktree add -b translate-batch-<N> /Users/chaowang/Develop/dl-wt-en-<N> main
   ```

2. 按批次表里的顺序逐篇翻译，每篇翻完、检查通过后提交一次：`git add en/<slug>/ && git commit -m "en: translate <slug>"`。不要 `git add -A`，不要 push，不要合并到 main。
3. 整批做完，在本文件末尾“批次记录”里追加这一批的记录（格式见下），单独提交一次。
4. 最后的回复里给出：翻译了哪些文章、commit 列表、问题清单。

## 批次

| 批次 | 文章 |
|---|---|
| 1（试点） | math-foundation, nn-basics, transformer-study |
| 2 | generative-models, generative-models-1-vae, generative-models-2-gan |
| 3 | diffusion-study, ddpm-from-scratch, ddim, flow-matching |
| 3b | score-sde, metrics |
| 4 | vit-clip, latent-diffusion, stable-diffusion, dit |
| 5 | lora, controlnet, t2i-adapter, ip-adapter, consistency-models |
| 6 | fast-video-diffusion, muse-realtime-avatar, llm-basics, gpt2-from-scratch |
| 7 | gpt2-to-llama, sft-dpo, grpo, moe, llava |
| 8 | 3d-basics, 3d-animation, nerf, 3dgs, triplane |
| 9 | large-scale-training, efficient-inference |

术语表页面（glossary）由主 agent 生成，不在批次里。`muse-realtime-avatar` 是 HTML 文件（`index.html`），英文版也写成 `en/muse-realtime-avatar/index.html`，保留它的 `<style>` 和结构，只翻文字。

## 批次记录

每批一节，格式：

```markdown
### 批次 N（日期，分支 translate-batch-N）

- 完成：slug1, slug2, …
- 术语：拿不准的译法，以及最后用的译法
- SVG：哪篇第几张、哪段文字放不下
- 含中文的图片文件：assets/…/xxx.png（推测是 matplotlib 图）
- 原文疑似有误：哪篇哪节，什么问题
- 其他
```

### 批次 1（2026-12-01，分支 translate-batch-1）

- 完成：math-foundation, nn-basics, transformer-study（各一个提交，检查通过，`jekyll build` 无错误）
- 术语：
  - 全站统一沿用 `_data/glossary.yml` 的 `en` 字段；表里没有的保留英文原词：teacher forcing、look-ahead mask、pad、Pre-LN / Post-LN、memory、context vector、logits。
  - transformer-study：`单词` 一律译 word，`词表` 译 vocabulary，`位置编码` 译 positional encoding，`交叉注意力` 译 cross-attention，`交叉熵` 译 cross-entropy；“逐位置前馈网络”译 position-wise feed-forward network；“易错点”译 Pitfalls，“要点回顾”译 Key takeaways，“自检”译 Self-check。
  - nn-basics 第 7.2 节开头“两个词的中文都带‘化’，英文完全不同”这句只对中文成立（正则化 / 归一化），没有逐字翻，改成了意译（英文里 regularization 与 normalization 读起来也像，但确实是两回事）；请审阅这句。
  - transformer-study 的 SVG 示意图里 x₁–x₄ 的“小猫 / 坐在 / 它 / 上面”逐词译为 kitten / sits on / it / top，英文不通顺，只是为了对应图下的说明（“它”与“小猫”最相关）；如果想更自然，可以整句重画。
- SVG：没有放不下的文字。transformer-study 的注意力 SVG 左侧标签“输入序列”译成 Inputs（原长度会压到第一个方框），其余文字长度都在框内。
- 含中文的图片文件（都是 matplotlib 图，由 `code/foundations/*.py` 生成，我没有重新生成，也没有改脚本）：
  - assets/math-foundation/kl-forward-reverse.png（图例“p（双峰）”）
  - assets/math-foundation/euler-heun.png（图例“Euler（1 阶）”“Heun（2 阶）”）
  - assets/nn-basics/warmup-cosine.png（标注“warmup 结束”）
  - assets/nn-basics/checkerboard.png（三个子图标题“转置卷积 k=3, s=2”等）
  - assets/nn-basics/depth-residual.png（标题“32 层 MLP，三分类螺旋数据”）
  - 其余 matplotlib 图（score-langevin、activations、optimizers、overfit）和 transformer-study 的全部图片（逐张看过 padding-mask、rnn-single-layer、qk-scores-phi，其余是引用的英文原图或公式图，未逐张打开）没有发现中文。
- 含中文的 JS：assets/viz/transformer.js 里有大量中文界面文字（约 226 行含中文），transformer-study 里的交互图（`data-viz="transformer"`）在英文页面仍会显示中文；按规范没有改。math-foundation / nn-basics 里其他 `data-viz`（norm、rotation）也要检查 assets/viz/*.js。
- 原文疑似有误 / 需要注意：
  - transformer-study 第 2.4.1、2.4.2 节两张 RNN 图（rnn-single-layer.png、rnn-two-layer.png）把循环权重画成了 b_i；原文图注已经说明，英文照译。
  - transformer-study 第 4.4 节 qk-scores-phi.png 的 query / key 形状画反，原文图注已说明，英文照译。
  - transformer-study 的 padding-mask.png 原文图注写“原出处未能确认”，英文照译。
  - transformer-study 的 `front matter` 里原文没有 `lang`，英文版加了 `lang: en`；原文 `description` 本来就是英文，原样保留。
- 其他：
  - 检查脚本的已知误报：transformer-study 有 4 个代码块（EncoderLayer、DecoderLayer、Transformer、SimpleLossCompute）报“changed beyond comments/strings”，原因是类的多行 docstring 里的中文被翻成英文，脚本只会剥离单行字符串；nn-basics 的 `Value` 类（第 11 个代码块）同理。这些代码本身没有改。
  - 无编号标题的锚点：transformer-study 中指向“一个手算的数值例子”的链接（正文第 4.4 节第 5 步），按 nn-basics 的做法改成英文标题的 kramdown 锚点 `#a-worked-numerical-example`；它依赖英文标题 “A worked numerical example” 不被改动。
  - 代码里原有注释较长的行（超过 95 字符）已改成上一行注释或缩短，代码本身不变。
  - 我没有运行任何 Python 脚本或实验代码；只运行了 `check_translation.py` 和 `jekyll build`。
