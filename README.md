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
date: 2026-11-26 14:00:00 -0800   # 用完整时间，同一天的多篇也能排序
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

## 系列（上一篇 / 下一篇）

文章底部的「系列」导航来自 [`_data/series.yml`](_data/series.yml)：每个系列按阅读顺序列出页面 URL（如 `/ddim/`）。新文章把自己的 URL 插到合适系列的合适位置即可；不在任何系列里的文章底部不显示导航。

## 其他自动生成的内容

- 首页卡片和文章标题下方的日期显示到「日」（`date` 字段），阅读时长按正文字数估算（去掉代码块和公式，约 500 字/分钟），不需要手写。
- 主题：右上角调色板按钮可选 6 个主题（浅色、深色、天蓝、樱粉、薰衣草、护眼米黄），默认跟随系统的浅色 / 深色，选择记在浏览器里。配色都在 `assets/notes.css` 末尾的 `[data-theme=…]` 变量里。文章里的图（`figure`、`img`）在深色模式下放在浅色卡片上，所以画 SVG 时按浅色背景设计即可。
