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
| 3dgen-overview | 3D generation: from SDS to multi-view reconstruction | the 3D generation overview |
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
| 3b | score-sde, metrics（完成） |
| 4 | vit-clip, latent-diffusion, stable-diffusion, dit（完成） |
| 5 | lora, controlnet, t2i-adapter, ip-adapter, consistency-models（完成） |
| 6 | fast-video-diffusion, muse-realtime-avatar, llm-basics, gpt2-from-scratch（完成） |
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

### 批次 2（2026-12-01，分支 translate-batch-2）

- 完成：generative-models, generative-models-1-vae, generative-models-2-gan（各一个提交，`check_translation.py` 全部 ok，`jekyll build` 无错误）；另有两个 `figs: FIG_LANG=en` 提交（vae、gan 各一个）。
- 术语：
  - 沿用 `_data/glossary.yml` 的 `en` 字段；表里没有的：后验坍缩 posterior collapse、码本 codebook、码字 codeword、死码字 dead codewords（VAE 篇 7.3 节易错点原文写 “dead code”，译成 dead codes）、梯度直通 straight-through estimator、码本 loss / commitment loss 保留 codebook loss / commitment loss、模式坍缩 mode collapse、评论家 critic、推土机距离 Earth Mover's distance、感知损失 perceptual loss、分数步长卷积 fractionally-strided convolution、投影判别器 projection discriminator、循环一致性 cycle consistency。
  - “易错点”译 Pitfalls，“参考答案”译 Answers，其余栏目名同第 1 批。
  - 中文教程类参考文献加 “(in Chinese)”：VAE 篇 [6]、[12]，GAN 篇 [4] 的中文版链接（链接文字译成英文并注明 in Chinese，否则检查脚本会报残留中文）。
- SVG：
  - generative-models：几张分类图里的长标签缩短了（如 “Implicit density”“Approx.: bound”“Independent pixels”），含义没变。
  - generative-models-1-vae：VQ-VAE 结构图（7.2 节）右侧 “重建 loss” 译成 “Recon. loss”（写全会超出 760 的 viewBox）；顶部码本框内的 “Codebook e ∈ ℝ^(K×D)” 在 160 宽的框里很紧，可能贴边，请在浏览器里看一眼。背景里的 SVG（含 7 条很长的 path）用脚本从原文逐字拷贝，没有改动。
  - generative-models-2-gan：背景的 D\* 示意图底部那行说明缩短为 “Densities cross at x = 1, where D* = 0.5; the generator pushes the orange curve right until D* = 0.5 everywhere”；3.5 节两条 loss 曲线图底部的提示行较长（约 100 个字符，约 570px），在 760 宽里放得下。三条很长的 path 同样是脚本拷贝。
- 含中文的图片文件（都是 matplotlib 图；已给脚本加 `FIG_LANG=en` 开关，没有运行；英文文章里的图片引用仍是原来的 `xxx.png`，英文图生成后要改成 `xxx-en.png`）：

  | 图片 | 脚本 | 类型 |
  |---|---|---|
  | assets/generative-models-1-vae/vae_recon_samples.png | code/vae/vae_figs.py | 需要训练：脚本读 `/tmp/vae_bce_sum.pt`、`/tmp/vae_mse_mean.pt`（`vae_exp.py` 训练，CPU 不到 1 分钟/个），仓库里没有这些权重 |
  | assets/generative-models-1-vae/vae_latent2d.png | code/vae/vae_figs.py | 需要训练：读 `/tmp/vae_z2.pt`（`vae_exp.py`，d = 2） |
  | assets/generative-models-1-vae/vq_recon.png | code/vae/vq_figs.py | 需要训练：读 `/tmp/vqvae.pt`、`/tmp/vq_prior.pt`、`/tmp/vae_bce_sum.pt`（`vqvae_exp.py`，CPU 约 16 分钟） |
  | assets/generative-models-1-vae/vq_samples.png | code/vae/vq_figs.py | 同上 |
  | assets/generative-models-2-gan/fmnist_samples.png | code/gan/gan_figs.py | 需要训练：读 `/tmp/gan_mlp.pt`、`/tmp/gan_dcgan.pt`（`mnist_gan.py`，CPU 约 9 分钟） |
  | assets/generative-models-2-gan/fmnist_curves.png | code/gan/gan_figs.py | 同上 |
  | assets/generative-models-2-gan/toy_8gaussians.png | code/gan/toy_exp.py | 需要训练：图在训练脚本末尾顺带画出（6000 步 × 3 种 loss）；注意这个脚本末尾还会重写 `toy_results.json`，英文模式下重跑会覆盖它 |

  - 没有中文的图：generative-models 的 pixelcnn_samples.png（`pixelcnn_exp.py` 用 PIL 直接存像素，图里没有文字，不用改脚本）。其余 `assets/generative-models/*.png` 都是外部图片（CS231n 课件、Doersch 教程、博客截图等，不是 `code/` 生成的）；我打开看过 ae-latent-histogram、autoencoder-vs-pca-mnist、latent-good-vs-bad、autoencoder-diagram、mlp-autoencoder-784-2、encoder-pretraining、vae-full-picture、doersch-gaussian-to-ring、vae-attributes-point，都是英文。其余（cs231n-*、conv-autoencoder、pixelrnn-dependency、pixelcnn-context-region、dcgan-generator、gan-*、vae-attributes-distribution、vae-attributes-sample-decode、vae-smile-point-vs-distribution）没有逐张打开。
- 原文疑似有误：
  - generative-models-1-vae 背景里的 VAE 结构图（vae-full-picture.png）原图把 “Probabilistic” 拼成 “Probilistic”，原文图注已经说明，英文照译。
  - generative-models-2-gan 4.3 节训练循环代码里的注释 “见 3.4 节”（指 `DCGenerator` / `DCDiscriminator`）应该是 4.4 节，英文译成了 “see Section 4.4”。
- 其他：
  - 指向无编号标题的链接：VAE 篇第 6 节、GAN 篇 5.4 节和第 6 节里的 “SD 篇的整体流程” 原来链到 `/stable-diffusion/#整体流程训练和推理两条数据流`，英文版链到页面 `/deep-learning/en/stable-diffusion/`（没有锚点），翻到 stable-diffusion 时可以改成英文标题的锚点。
  - 英文页面里指向还没翻译的文章（llm-basics、metrics、latent-diffusion、stable-diffusion）的链接，目前会 404，要等对应批次完成后才有效：llm-basics 的 `#sec-2.2`、`#sec-4.2`，metrics 的 `#sec-4`、`#sec-6`。
  - 代码里原有注释较长的行（超过 95 字符）已改成上一行注释或缩短；VAE 篇 `TinyGPT` 和 GAN 篇 `PatchDiscriminator`、`adaptive_weight` 的 docstring 拆成两行或缩短，代码本身没有改。
  - 检查脚本：没有遇到误报。`$$` 数量不一致、残留中文等提示都是我自己的疏漏，已改正。
  - 我没有运行任何 Python 脚本或实验代码；只运行了 `check_translation.py`、`jekyll build`，以及对改过的画图脚本做 `ast.parse` 语法检查。

### 批次 3（2026-12-01，分支 translate-batch-3）

- 完成：diffusion-study, ddpm-from-scratch, ddim, flow-matching（各一个 `en: translate <slug>` 提交，另有 `en: ddim wording fix` 一个小修；`check_translation.py` 全部 ok，`jekyll build` 无错误）；另有一个 `figs: FIG_LANG=en for flow-matching` 提交。
- 术语：
  - 沿用 `_data/glossary.yml` 的 `en` 字段；表里没有的：正弦时间步嵌入 sinusoidal timestep embedding、类别条件 class-conditional、空类别 null class、非马尔可夫 non-Markovian、反演 inversion、球面插值 slerp、速度场 velocity field、条件流匹配 conditional flow matching (CFM)、Reflow 保留原文。
  - “易错点”译 Pitfalls，“参考答案”译 Answers，其余栏目名同前两批。
- SVG：
  - ddpm-from-scratch：背景图、数据流图、Tiny U-Net 图里的长标签缩短了（如 “mostly noise”“random step t”“mixes x0 and noise (formula below)”“(optional: attention)”“up convT ×2”“time_emb → each res block”），坐标没改。
  - ddim：几何示意图里的步骤文字缩短（如 “1. Estimate the noise with the network; recover x̂0”）。
  - flow-matching：速度场示意图不需要缩短。
  - diffusion-study：没有改动 SVG 的长度。
- 含中文的图片文件：
  - 已加 `FIG_LANG=en` 开关（没有运行，只做 `ast.parse`；英文文章里的图片引用仍是 `xxx.png`，生成英文图后要改成 `xxx-en.png`）：

    | 图片 | 脚本 | 类型 |
    |---|---|---|
    | assets/flow-matching/toy_paths.png | code/flow/toy_figs.py | 读已有结果：读 `/tmp/flow_toy.pt`（`toy_exp.py` 训练产物，仓库里没有） |
    | assets/flow-matching/toy_steps.png | code/flow/toy_figs.py | 同上 |
    | assets/flow-matching/fmnist_steps.png | code/flow/fmnist_figs.py | 需要训练：读 `/tmp/flow_fmnist.pt`（`fmnist_fm.py`）；注意这个脚本末尾会重写 `fmnist_results.json` |
    | assets/flow-matching/fmnist_solvers.png | code/flow/fmnist_figs.py | 同上 |
    | assets/flow-matching/fmnist_curve.png | code/flow/fmnist_figs.py | 读已有结果：读 `fmnist_train.json`（仓库里有），但和其余图在同一脚本里 |
  - 在 `code/` 里找不到生成脚本的图片（diffusion-study、ddpm-from-scratch、ddim 的所有 png）：diffusion-study 的 7 张，ddpm-from-scratch 的 7 张，ddim 的 5 张。ddpm-from-scratch 和 ddim 的图没有对应脚本（`code/diffusion/` 只有 src、tests 和 check_env），我没有逐张打开看是否含中文，需要人工确认；英文文章里仍引用原图。
- 原文疑似有误：
  - diffusion-study 的 `reverse-process-steps.png` 原图的文字和正文计算不一致，且漏了下标 t；英文图注里已经说明，按原文翻译。
- 其他：
  - 指向无编号标题的链接（Stable Diffusion 篇）写成 `/deep-learning/en/stable-diffusion/`，没有锚点。
  - 指向还没翻译的文章（score-sde, latent-diffusion, dit, stable-diffusion, glossary）的链接目前会 404，链接写成 `/deep-learning/en/<slug>/`。
  - ddpm-from-scratch 里一处 `.shape == (2, 1, 28,\n 28)` 的折行代码按原文保留。
  - 代码里超过 95 字符的注释行改成上一行注释或缩短；ddpm-from-scratch 的 summary 缩短到 60 词以内；flow-matching 里几个 docstring 拆成两行，代码本身没有改。
  - 检查脚本：没有误报；`$$` 数量不一致都是我把公式符号写成了英文单词，已改正。
  - 我没有运行任何 Python 脚本或实验代码；只运行了 `check_translation.py`、`jekyll build`，以及对改过的画图脚本做 `ast.parse` 语法检查。

### 批次 3b + 4（2026-12-01，分支 translate-batch-4）

- 完成：score-sde, metrics, vit-clip, latent-diffusion, stable-diffusion, dit（各一个 `en: translate <slug>` 提交；`jekyll build` 无错误）。`check_translation.py` 除 stable-diffusion 外全部 ok；另有三个 `figs: FIG_LANG=en` 提交（score-sde、vit-clip、dit）。这批每篇由一个子代理翻译，主 agent 逐篇复查检查结果后提交。
- 术语：
  - 沿用 `_data/glossary.yml` 的 `en` 字段；表里没有的：预测-校正 predictor-corrector、方差爆炸/保持 variance exploding/preserving、转移核 transition kernel、概率流 ODE probability flow ODE、精确似然 exact likelihood、感知压缩/语义压缩 perceptual/semantic compression、缩放因子 scaling factor、对比损失 contrastive loss、双塔 two-tower / dual-encoder、提示集成 prompt ensembling、线性探针 linear probe、标签丢弃 label dropout、联合注意力 joint attention、双流/单流 double-stream/single-stream、门控 gate、空类别 null class。
  - vit-clip 里“位置编码”译 position embedding（ViT 论文和 torchvision 的说法），和 transformer-study 的 positional encoding 不同。
  - vit-clip 标题 “2020 年之前的视觉模型” 译成 “2020 and earlier: vision models before ViT”，因为检查脚本把开头的数字当节号，英文标题必须也以 “2020” 开头。
  - “易错点”译 Pitfalls，“参考答案”译 Answers，其余栏目名同前几批。
- SVG（都只按字符宽度估算，没有在浏览器里看，请重点看这些）：
  - score-sde：图 2、图 3 的面板标题和右侧三个框的文字缩短过（如 “Reverse SDE: f − g²s, + noise”）。
  - metrics：图 1、图 2 的面板标题缩短；“② Poor quality: off the data” 在 185 px 面板里最紧。
  - vit-clip：第 2 张 SVG 底部图注约 150 字符，可能超出 760 的 viewBox；“+ position emb.” 在 x=-4 处可能偏紧；第 3 张（CLIP）的 “ViT, take [CLS] → proj.” 和底部说明靠近边缘。
  - latent-diffusion：图 3 图例缩短、底部说明拆成两行（y≈460/470）；图 2 标签缩短。
  - stable-diffusion：背景数据流图里 “divide by 0.18215 first”（110 px 宽的 VAE decoder 框）、“Two text conditions” 较紧，“CLIP text encoder”“Random latent noise”“Image caption” 靠近框边。
  - dit：图 2 里 “split into β₁, γ₁, α₁, β₂, γ₂, α₂ (weights init. to 0)” 几乎填满 310 px 的框；“Input” 取代了 “输入 token”。
- 含中文的图片文件（已加 `FIG_LANG=en` 开关，没有运行，只做 `ast.parse`；英文文章里的图片引用仍是 `xxx.png`，生成英文图后要改成 `xxx-en.png`）：

  | 图片 | 脚本 | 类型 |
  |---|---|---|
  | assets/score-sde/toy_langevin.png, toy_score_error.png, toy_samplers.png, toy_paths.png | code/score/toy_figs.py | 需要训练产物：读 `/tmp/score_e1.pt`、`/tmp/score_paths.pt`（`toy_exp.py`）和 `toy_results.json` |
  | assets/score-sde/fmnist_eta.png, fmnist_grid.png | code/score/fmnist_sde.py | 需要权重：读 `/tmp/unet_cont.pt`（`code/dit/train_unet_cont.py`）和 `/tmp/fmnist_clf.pt`；运行时会重写 `fmnist_results.json` |
  | assets/vit-clip/data_size.png | code/vitclip/figs.py | 读已有结果：`data_size.json` |
  | assets/vit-clip/clip_curves.png | code/vitclip/figs.py | 读已有结果：`clip_results.json` |
  | assets/vit-clip/pos_embed_sim.png, clip_retrieval.png, clip_zeroshot_matrix.png | code/vitclip/figs.py | 需要权重：`/tmp/vit_60000.pt`、`/tmp/clip_tiny.pt`（`exp_data_size.py`、`exp_clip.py`，各约 4 分钟 CPU）；脚本会重写 `pos_embed_stats.json` |
  | assets/dit/dit_vs_unet.png, dit_curves.png | code/dit/eval_figs.py | 需要权重：`/tmp/dit_*.pt`、`/tmp/flow_fmnist.pt`、`/tmp/fmnist_clf.pt`、`/tmp/unet_cont.pt`；脚本会重写 `eval_results.json` |
  | assets/dit/dit_longer.png | code/dit/eval_longer.py | 同上（从 `eval_figs.py` 导入 `tr`/`figpath`） |
  | assets/dit/dit_vs_unet_7500.png, dit_curves_7500.png | code/dit/eval_7500.py | 同上 |

  - 没有中文的图：metrics 的 sets.png、sample_size.png、precision_recall.png 由 `code/metrics/metrics_exp.py` 生成，脚本里没有中文，不用改；latent-diffusion 的 4 张图由 `code/ldm/ldm.py` 生成，只用 `plt.imsave`，没有文字。
  - 找不到脚本的图片：stable-diffusion 的 15 张（down_block、mid_block、up_block、schedule、time_res_block、spatial_cross_attention、unet_overview、sd15_*）都不是 `code/` 生成的；我只打开看了 schedule.png 和 time_res_block.png，两张都是英文。其余没有逐张打开。
- 原文疑似有误（照原意翻译）：
  - stable-diffusion 5.6 节：DownBlock/UpBlock 的图示描述和代码不一致（原文已说明以代码为准）；5.7 节 `unet_overview.png` 图注说图里 `x_skip4` 的 shape 画错（原文已说明）；6.5、6.6、6.8 节图注里有通道数和 UpBlock 编号对不上的说明（原文已说明）。
  - stable-diffusion 4.2 节易错点 3 说“约 7%”（√ᾱ≈0.068），3.2 节易错点说方差大“30 倍”，实际 1/0.18215≈5.5 是标准差的倍数，答案 4 又说“5 倍”，几处数字口径不一致。
  - metrics 8.2 节观察 5 说第一行所有指标“最好”，但那一行的 KID −0.07 和 precision 0.879 并不是严格最优；8.3 节说 KID 误差棒“约 0.5”，没有和数据核对。
  - vit-clip 4.3 节 loss 下限约 2.96 只是估计值；2.7 节说论文的 L 参数量 307M 与实现差约 3M；4.1 节链到 “DiT 第 7.1 节”，没有核对该节存在。score-sde 8.4 节说 Tiny U-Net 训练到 7500 步引用 DiT 篇 7.1 节，也请核对。
  - dit 7.1 节 “这个实验能说明什么” 与前一段 “这个对比的结论要打折扣” 内容有重复，两段都保留。
- 其他：
  - 检查脚本：stable-diffusion 有 4 个误报（代码块 3、5、18、20 是 ```` ```text ```` 块，里面是翻译过的说明文字/树状结构，脚本把它当代码改动）；已核对原文和译文，这几块只是翻译了文字。其余没有误报。
  - 指向还没翻译的文章（ip-adapter、controlnet、llm-basics、llava、gpt2-to-llama、fast-video-diffusion、large-scale-training、consistency-models、glossary 等）的链接目前会 404，链接写成 `/deep-learning/en/<slug>/#sec-N`。
  - 指向无编号标题的链接没有锚点：Stable Diffusion 篇“整体流程”、DDIM 篇和 DiT 篇的“背景”。
  - latent-diffusion 里中文指向 SD 篇 6.2–6.4 节的链接合并成了一个 `#sec-6.2`。
  - 代码里超过 95 字符的注释行已移到上一行或缩短，多个 docstring 拆成两行，代码本身没有改；`.permute(0, 3,\n 1, 2)` 的折行按原文保留。
  - 我没有运行任何 Python 脚本或实验代码；只运行了 `check_translation.py`、`jekyll build`，以及对改过的画图脚本做 `ast.parse` 语法检查。

审阅（主 agent）：
- 段落长度比（英文词数 / 中文字数）中位数 0.76–0.82，和前几批一致，没有疑似漏译的节。
- `check_translation.py` 现在把 ```` ```text ```` 块当作正文，stable-diffusion 的 4 个误报消失。
- SVG 在浏览器里量过：真正被裁掉的是 vit-clip 图 1、图 2 和 latent-diffusion 图 1 的底部说明，已缩短或拆成两行；其余提到的“偏紧”都在框内。
- 英文图：vit-clip 的 `data_size`、`clip_curves` 只读已有结果，已生成 `-en` 版本并改了引用（`clip_curves` 的英文标题缩短过）；其余需要权重的图列进 PLAN.md 的“英文版的实验图”。stable-diffusion 的 15 张图逐张看过，都是英文。
- “原文疑似有误”：stable-diffusion 的 7%、30 倍、5 倍并不矛盾（分别是信号系数、方差比、标准差比），没改；metrics 8.2 观察 5 改成“FID、KID、IS 和召回率最好，精确率接近最高”，8.3 的 KID 误差棒按 `metrics_results.json` 改成“N ≥ 500 时约 0.5，N = 250 时约 1.4”（中英文都改）；DiT 第 7.1 节存在，链接没问题。

### 批次 5（2026-12-02，独立 worktree 并行合并）

- 完成：lora, controlnet, t2i-adapter, ip-adapter, consistency-models（各一个 `en: translate <slug>` 提交，另有一个 `figs: FIG_LANG=en for consistency-models` 提交；`check_translation.py` 全部 ok，`jekyll build` 无错误；已运行 `resolve_section_links.py` 解析所有已翻译页面的 `#sec-N` 锚点）。
- 术语：沿用 `_data/glossary.yml` 与前几批习惯；`adapter` 一律保留英文；“零初始化”译 zero initialization，“组合”译 composing/combining。
- SVG（按字符宽度估算，待后续浏览器抽查）：
  - lora：7.1 节（SD U-Net 里的 LoRA 位置）、8.1 节（DreamBooth）、9.1 节（AnimateDiff）部分较长标签在框内偏紧。
  - controlnet：第 1 张单 block 图右下角三行说明与 “trainable, starts from F's weights” 偏紧；第 2 张整体结构图 “Cond. encoder”“zero conv last” 偏紧。
  - t2i-adapter：3 张 SVG 均已缩短文字避免压框。
  - ip-adapter：1.3 节和 4.1 节两张图里部分说明文字在框内偏紧。
  - consistency-models：1.2 节唯一一张 SVG 底部说明已缩成一行。
- 含中文的图片文件：
  - lora、controlnet、t2i-adapter 的 matplotlib 图标签本来就是英文；ip-adapter 全为内联 SVG。
  - consistency-models 的 2 张图已加 `FIG_LANG=en` 开关（未重跑，英文页暂沿用原文件名）：
    - `assets/consistency-models/toy_grid.png`（`code/consistency/toy_figs.py`，需 `/tmp/cm_toy_samples.pt`）
    - `assets/consistency-models/fmnist_samples.png`（`code/consistency/eval_fmnist.py`，需 `/tmp/cm_cd.pt` 等权重）
- 原文小修：顺手修正了 `controlnet/index.md` 第 13 节自检第 10 题的笔误 “T3I-Adapter 篇” → “T2I-Adapter 篇”。
- 剩余 404 链接（均指向尚未翻译的后续批次文章）：`fast-video-diffusion`（3 处）、`large-scale-training`（4 处）、`efficient-inference`（1 处）。

### 批次 6（2026-12-02，独立 worktree 并行合并）

- 完成：fast-video-diffusion, muse-realtime-avatar（HTML 版）, llm-basics, gpt2-from-scratch（各一个 `en: translate <slug>` 提交；`check_translation.py` 除 `llm-basics` 第 6 块上下文学习 prompt 示例误报外全部 ok；已运行 `resolve_section_links.py` 解析所有已翻译页面锚点）。
- 含中文的图片文件：4 篇均无含中文的 matplotlib 图（`fast-video-diffusion`、`muse-realtime-avatar` 全为内联 SVG；`llm-basics` 的 `bpe_ngram.png` 和 `gpt2-from-scratch` 的 `train_curve.png` 标签本来就是英文）。
- SVG（按字符宽度估算，待后续浏览器抽查）：
  - fast-video-diffusion：图 3 说明句偏长。
  - muse-realtime-avatar：图 1/2/4/5 部分框内文字偏紧，已缩短并拆行。
  - llm-basics、gpt2-from-scratch：各两张 SVG，部分长标签偏紧。
- 原文小修：修正了 `gpt2-from-scratch` 中英文前置知识里神经网络基础节号“5、6、9、10” → “6、7、10、11”（与锚点一致）。
- 已知例外：`llm-basics` 第 8.1 节上下文学习示例（无语言标记的代码块 6）从英译中换成 GPT-3 论文原版英译法示例，触发 `check_translation.py` 单条误报。


