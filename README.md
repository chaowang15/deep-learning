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
- 文章主要讲的每个具体模型或算法都要有自己的标签（如 DDPM、ViT、CLIP、LoRA），没有就先加到 `tags.yml` 的 `named` 组。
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
## 背景            前置知识（带链接）、直观解释、一张示意图、一个手算的数值例子、一段可以运行的最小代码
## 0. 全文路线     表格：节 | 内容 | 要点；最后一行是“总结、自检、要点回顾”
## 1. 符号约定     表格：公式符号 | 含义 | 代码变量 | shape
## 2. … N-3.       正文
## N-2. 总结       对照表或几段话，把全文的结论放在一起比较
## N-1. 自检       问答题，答案折叠
## N. 要点回顾     列表：每条一句话的结论，最后是易错点
```

- 一级以下的标题都用中文，不写“背景和初衷 Background”这样的中英混排。
- 正文里的代码检查（一组 `assert`）放在实现那一节的最后一个小节，标题叫“代码检查”，不放在“自检”里。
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

## 其他自动生成的内容

- 首页卡片和文章标题下方的日期显示到「日」（`date` 字段），阅读时长按正文字数估算（去掉代码块和公式，约 500 字/分钟），不需要手写。
- 主题：右上角调色板按钮可选 6 个主题（浅色、深色、天蓝、樱粉、薰衣草、护眼米黄），默认跟随系统的浅色 / 深色，选择记在浏览器里。配色都在 `assets/notes.css` 末尾的 `[data-theme=…]` 变量里。文章里的图（`figure`、`img`）在深色模式下放在浅色卡片上，所以画 SVG 时按浅色背景设计即可。
