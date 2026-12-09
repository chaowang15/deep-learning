# Deep Learning 技术博客

Chao Wang 的深度学习技术博客，发布在
[https://chaowang15.github.io/deep-learning/](https://chaowang15.github.io/deep-learning/)。

使用 Jekyll 构建，由 GitHub Pages 部署。每篇文章是一个目录下的 `index.md`，图片放在 `assets/<文章名>/`。

本地预览：

```bash
jekyll serve --baseurl /deep-learning
```

然后打开 `http://localhost:4000/deep-learning/`。

## 新增文章

首页卡片由 `index.md` 自动生成，不需要手动编辑首页。首页按 [`_data/series.yml`](_data/series.yml) 里的分类和顺序（从基础到前沿）排列，新文章要把 URL 插进合适的分类；文末的上一篇 / 下一篇也按这个顺序。侧栏的“最新文章”按 `date` 排序。新文章在 front matter 里写好这几项即可：

```yaml
---
layout: note
title: "标题"
description: "一句话描述"
date: 2026-11-26 14:00:00 -0800   # 第一次发布到本站的时间，用完整时间，同一天的多篇也能排序
tags: [Diffusion, DDIM, Sampling]     # 1-6 个，必须用 _data/tags.yml 里的名字
keywords: >-
  English keywords (only used for the page's <meta>, not shown on the card).
summary: >-
  卡片上的中文摘要。
---
```

没有 `summary` 的页面不会出现在首页列表里；有 `summary` 但不在 `series.yml` 里的文章会显示在首页最后的“其他”分类。

## 标签

首页右侧的 Topics 面板和卡片上的标签来自每篇文章 front matter 里的 `tags`。可用的标签、分组和显示顺序在 [`_data/tags.yml`](_data/tags.yml)：

- 每篇选 1–6 个，顺序为：模型类别 → 具体模型/算法 → 方法与技巧 → 系统与应用。名字要和 `tags.yml` 里的 `name` 完全一致（含空格和大小写；带 `&` 的要加引号，如 `"Video & Avatar"`）。
- 标签表示一个方向或概念，是读者会拿来筛选“这一类文章”的词。具体模型或算法只有在同时满足两点时才单独做标签：文章主要讲的就是它，并且它代表一个方向而不只是一篇论文（如 DDPM、ViT、CLIP、LoRA、NeRF、3DGS）。只在某一节里讲到的方法、影响面较小的单篇论文（如 Plenoxels、TensoRF、LCM）不打标签，用搜索就能找到。符合条件但还没有的标签，先加到 `tags.yml` 的 `named` 组。
- 具体方法同时带上它所属的大类：DDPM / DDIM / LDM / DiT / Score SDE / Rectified Flow 以及 Flow Matching、Consistency Models 都加 `Diffusion`；VQ-VAE 加 `VAE`；ViT / CLIP 加 `Transformer`；ControlNet / T2I-Adapter / IP-Adapter 加 `Control` 和 `Stable Diffusion`。
- 只在某一小节顺带提到的内容不打标签。完整规则写在 `tags.yml` 文件开头。
- 现有标签不够用时，先在 `tags.yml` 里加一项（选好 `group`），再在文章里用。不在 `tags.yml` 里的标签不会出现在筛选面板。
- 可以用 `#tag=<slug>` 直接链接到筛选结果，比如 `/deep-learning/#tag=diffusion`。

## 分类和阅读顺序（上一篇 / 下一篇）

[`_data/series.yml`](_data/series.yml) 定义全站的阅读顺序：分类从基础到前沿排列，每个分类里的文章由浅入深。首页按这个顺序分组显示卡片；文章底部的“阅读顺序”导航按全站顺序给出上一篇 / 下一篇，会跨分类。新文章把自己的 URL 插到合适分类的合适位置即可；不在 `series.yml` 里的文章底部不显示导航。

日期只用于“最新文章”和卡片上的显示，不影响阅读顺序。

## 写作规范

所有文章都按下面的约定写，修改旧文章时也按这个统一。

### 文章骨架

```text
## 参考资料        一段说明主要参考了什么，然后是文献列表
## 0. 全文路线     表格：节 | 内容 | 要点；最后一行是“总结、自检、要点回顾”
   ### 前置知识    带链接的清单
## 1. 背景         从问题出发的导读，见下
## 2. 符号约定     表格：公式符号 | 含义 | 代码变量 | shape
## 3. … N-3.       正文
## N-2. 总结       对照表或几段话，把全文的结论放在一起比较
## N-1. 自检       问答题，答案折叠
## N. 要点回顾     列表：每条一句话的结论，最后是易错点
```

- **第 1 章背景**读起来像一篇稍微科普的导读，让没学过这个主题的人看懂：这个领域遇到了什么问题，最朴素的办法为什么不够，本文的方法怎样解决、巧妙在哪里，大致的 pipeline 是什么样；用例子、类比和示意图。可以有公式，但要简单，每个符号都解释为什么要用。不放代码，不出现正文才推导的公式；结尾一小段说明读完应该知道什么、后面各章怎样展开。和后文重复的内容只预告一句并链接。如果正文里本来就有一章作者写的“出发点 / 回顾”（例如 VAE 的 latent 空白、GAN 的两人博弈、Transformer 的 RNN 回顾），它就是背景，挪到第 1 章并保持原来的流程，新内容补进这一章里，不另起一章。
- **手算的数值例子**放在它验证的那个结论讲完之后，作为那一节的最后一个小节（例如“手算一遍”）。
- **一段可以运行的最小代码**放在实现那一节的开头（例如“最小版本”）；没有单独的实现章时，放在它验证的结论之后。
- 章节重新编号后，其他文章指过来的链接用 `code/tools/remap_section_links.py` 统一修（每次重编号只跑一次），再跑 `resolve_section_links.py`。

- 一级以下的标题都用中文，不写“背景和初衷 Background”这样的中英混排。
- 正文里的代码检查（一组 `assert`）放在实现那一节的最后一个小节，标题叫“代码检查”，不放在“自检”里。
- 正文不用折叠块（`<details>`）：推导、直觉和延伸说明直接写进它所解释的那部分文字里，不另起独立的推导段。并入后内容变长的部分提升为独立小节（标题最多三层，再往下用编号段落）。并列或分步的加粗首句段落用 1.、2. 编号，里面再分用 (1)、(2)。只有自检题的“参考答案”折叠起来。
- 术语表页面（`/glossary/`）不用这个骨架。

### 参考资料

```markdown
本文主要参考 XX [[1]](#ref-1) 和 YY [[2]](#ref-2)；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文**：作者. *标题*. 会议 年份. [arXiv:xxxx](https://arxiv.org/abs/xxxx)。一句话说明本文用到了它的哪一部分。
```

正文引用写成 `[[n]](#ref-n)`。

### 自检

```markdown
1. 问题一？
2. 问题二？

<details markdown="1">
<summary>参考答案</summary>

1. 答案一。
2. 答案二。

</details>
```

### 引用其他文章

- 链接写成 `[DDPM 篇第 7 节](/deep-learning/ddpm-from-scratch/#7-采样反向过程)`，文字里的节号要和目标标题一致。
- 术语第一次出现时如果本文不解释，在术语后面加“（见[…第 N 节](…)）”，括号后面不留空格，不要把一个词拆开，不要放在加粗里面。
- 同一个内容在多篇文章里出现时，选一篇详细讲（通常是阅读顺序里最早、或者专门讲它的那篇），其他文章写一两句结论并链接过去，再说明本文用到它的方式和本文特有的部分（例子、假设、扩展）。
- 说“上一篇 / 下一篇”之前先对照 `series.yml`；不确定时写文章名。

### 排版

- 中文用弯引号 “”，不要用直引号 ""（kramdown 会把中文旁边的直引号都转成右引号）。
- 中文和英文、数字之间留一个空格；中文标点用全角。
- 公式用 `$$…$$`（行内和独立公式都是），公式编号写成 `<span id="eq-n"></span>`，引用写“式 (n)”。
- 图用 `<figure>` 加 `<figcaption>`，图注写清楚图里画的是什么；不是自己画的图注明来源。图片文件名用有意义的英文名，不用 `Untitled 3.png` 这种导出名。

### 记号

全站默认使用下面的记号。某篇文章必须用别的写法（比如沿用论文的记号）时，在它的“符号约定”里写明和这里的对应关系。

| 内容 | 记号 |
|---|---|
| 高斯分布 | $$\mathcal N(\mu, \sigma^2)$$，第二个参数是方差 |
| 散度 | $$\mathrm{KL}(p \Vert q)$$、$$\mathrm{JS}(p \Vert q)$$ |
| batch、通道、高、宽 | $$B, C, H, W$$ |
| Transformer 宽度、头数、每个头的维度 | $$d$$（即原论文的 $$d_{model}$$）、$$h$$、$$d_h = d/h$$（即原论文的 $$d_k$$） |
| 层数、序列长度、词表大小、K/V 头数 | $$L, T, V, h_{kv}$$ |
| 残差流 | $$x$$（不用 $$h$$，$$h$$ 只表示头数） |
| 参数量、训练 token 数 | $$N, D$$（训练计算量约 $$6ND$$） |
| 离散时间扩散 | $$t = 1, \dots, T$$，$$\alpha_t = 1 - \beta_t$$，$$\bar\alpha_t = \prod_{s \le t} \alpha_s$$，$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$ |
| 连续时间扩散 / Flow Matching | $$t \in [0, 1]$$，$$t = 0$$ 是数据，$$t = 1$$ 是噪声 |
| CFG | $$\epsilon_u + w(\epsilon_c - \epsilon_u)$$，$$w = 1$$ 是普通的条件生成；论文写成 $$(1+w)\epsilon_c - w\epsilon_u$$ 时要换算 |
| latent | 写“latent”，第一次出现时写“latent（隐变量）” |

### 交互式可视化

文章里可以嵌入用原生 JavaScript 写的交互图（不用构建工具、不用 npm）。现有的组件：

| 名字 | 文章和位置 | 内容 |
|---|---|---|
| `transformer` | Transformer 第 4.1 节 | 结构浏览器：点选模块看 shape、公式、代码，逐步走完一次前向 |
| `norm` | 神经网络基础第 10.1 节 | BatchNorm / LayerNorm / InstanceNorm / GroupNorm 的统计范围 |
| `rotation` | 三维基础第 3.1 节（`data-mode="gimbal"`）、第 4 节（`data-mode="slerp"`） | 万向节锁；欧拉角插值和 slerp 的对比（three.js） |
| `kl-basic` | 数学基础第 7.2.1 节 | KL 散度的定义：p、q 两条曲线和逐点贡献 p log(p/q)，切换形状、拖动平移、缩放 q，看净面积怎样变化 |
| `kl` | 数学基础第 7.2.2 节 | 前向 KL（mode covering）与反向 KL（mode seeking）的交互式单高斯拟合对比 |

**在文章里使用。** 在要放图的位置写一个占位元素，外面套 `figure`，和其他图一样写图注；占位元素里的文字是不支持 JavaScript 或加载失败时显示的说明：

```html
<figure class="viz-figure">
<div class="viz" data-viz="norm"><p class="viz-fallback">这里是一个……的交互图，需要启用 JavaScript 才能显示。</p></div>
<figcaption>一句话说明画的是什么、怎么操作。</figcaption>
</figure>
```

不需要改 front matter 或 layout：`assets/notes.js` 找到页面上的 `.viz[data-viz]`，在它快滚动到可见区域时才加载 `assets/viz/<名字>.js` 和 `assets/viz/viz.css`（带和其他资源相同的 `?v=` 缓存版本号），所以没有交互图的页面不会多任何请求。占位元素上的其他 `data-*` 属性可以给组件传参数（例如 `rotation` 的 `data-mode`）。

正文里有 `data-viz` 的文章会自动在首页卡片标题旁和文章日期行里显示“可交互”徽章，并出现在首页筛选面板“形式”一组的“可交互”里（`#tag=interactive`）。这不是学术标签，不要写进 front matter 的 `tags`。

**新增组件。** 新建 `assets/viz/<名字>.js`，用一个立即执行的函数包起来，最后注册：

```js
(function () {
  "use strict";
  function init(el) {
    // el 是占位元素：把内容画进去；需要异步加载时返回一个 Promise
  }
  window.NoteViz.define("<名字>", init);
})();
```

`init` 抛出异常、返回的 Promise 被拒绝或者脚本加载失败时，占位元素里会显示“加载失败”。需要第三方库时在 `init` 里用 `import()` 从 CDN 加载并写死版本号（参考 `rotation.js` 加载 three.js 的写法），不要在页面一打开时就加载。

**配色。** 组件跟随 6 个主题，不放在深色模式下给普通图片用的浅色卡片上（`figure.viz-figure` 已经排除）。样式写在 `assets/viz/viz.css`，每个组件一节，类名用两三个字母的前缀（`tx-`、`nv-`、`rv-`）。颜色只用这些变量：`--viz-bg`（组件背景）、`--viz-panel`（工具栏、次级面板）、`--viz-line`（边框）、`--viz-text`、`--viz-muted`、`--viz-accent`（主按钮、当前步骤），以及分类用的色相 `--viz-blue`、`--viz-orange`、`--viz-amber`、`--viz-green`、`--viz-red`、`--viz-pink`、`--viz-violet`、`--viz-teal`、`--viz-gray`；浅色底和描边用 `color-mix(in srgb, var(--viz-blue) 15%, var(--viz-bg))` 这样从色相和背景混出来，深色主题下自动正确。色相在 `[data-theme="dark"] .viz` 里有一套更亮的值，新加色相时两处都要写。按钮用公共的 `.viz-btn`（`.viz-btn--primary`、`.viz-btn--ghost`）和分段按钮 `.viz-seg`。改完要在 6 个主题下都看一遍，深色最容易出问题。

**尺寸。** 正文栏约 800–900px 宽，组件宽度占满正文栏，高度尽量不超过一屏（约 700–900px）。手机宽度（390px）下不能横向溢出：两栏的布局在窄屏改成上下排列，SVG 用 `viewBox` 加 `width: 100%` 缩放，缩小后看不清的文字在 `@media (max-width: 560px)` 里放大。所有交互都要支持触摸：悬停的效果同时给点击（点击固定选中），拖动的画布用 `touch-action: pan-y`，不要挡住页面的上下滚动。

**公式。** 组件里的公式可以直接写 Unicode（ψ、θ、dₕ），或者写成 `\(…\)` / `\[…\]` 后调用页面已有的 MathJax：`MathJax.startup.promise.then(() => MathJax.typesetPromise([el]))`，替换内容之前先 `MathJax.typesetClear([el])`。

## 英文版

英文页放在 `en/<slug>/index.md`（front matter 有 `lang: en`），网址 `/deep-learning/en/<slug>/`，`<slug>` 和中文页相同。英文首页是 `en/index.md`，搜索索引是 `en/search.json`。

- 界面文字在 [`_data/i18n.yml`](_data/i18n.yml)（`zh` / `en` 两套），模板通过 `_includes/lang.html` 取当前语言；分类名和描述在 `series.yml` 的 `name_en` / `desc_en`，标签分组在 `tags.yml` 的 `label_en`。
- `series.yml` 里只写中文网址；英文页面按 `/en` + 网址自动对应。还没翻译的文章在英文首页和阅读顺序里链接到中文原文，并标上“Chinese”。
- 右上角的 EN / 中文按钮只在对应语言的页面存在时显示。
- 翻译的规则、术语、文章英文标题和批次安排见 [`TRANSLATION.md`](TRANSLATION.md)；`code/tools/check_translation.py <slug>` 对照中英文的结构。

## 其他自动生成的内容

- 首页卡片和文章标题下方的日期显示到「日」（`date` 字段），阅读时长按正文字数估算（去掉代码块和公式，约 500 字/分钟），不需要手写。
- 主题：右上角调色板按钮可选 6 个主题（浅色、深色、天蓝、樱粉、薰衣草、护眼米黄），默认跟随系统的浅色 / 深色，选择记在浏览器里。配色都在 `assets/notes.css` 末尾的 `[data-theme=…]` 变量里。文章里的图（`figure`、`img`）在深色模式下放在浅色卡片上，所以画 SVG 时按浅色背景设计即可。
