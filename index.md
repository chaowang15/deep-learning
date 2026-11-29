---
layout: note
title: "Deep Learning 学习笔记"
description: "Deep learning technical notes and study blog."
tag_panel: true
---

# Deep Learning 学习笔记

<p class="note-index-intro">
  这里整理我在学习和复盘 deep learning 过程中的技术笔记，重点放在数学基础、生成模型、Transformer 架构和代码实现细节。文章按一条从基础到前沿的学习路线排列，分成若干阶段并统一编号，建议按顺序阅读；也可以用标签按主题筛选。
</p>

<div class="tag-bar">
  {% include tag-filters.html %}
</div>

<div class="tag-status" data-tag-status hidden>
  <span><span data-tag-status-kind>标签</span> <b class="tag-status-name" data-tag-status-name></b> · <span data-tag-status-count></span> 篇</span>
  <button type="button" class="tag-status-clear" data-filter="" data-filter-clear>清除筛选 ×</button>
</div>

<div class="note-index-list" data-note-list>
  {%- assign k = 0 %}
  {%- assign listed = "" | split: "" %}
  {%- for s in site.data.series %}
  <section class="note-stage" data-note-stage id="stage-{{ forloop.index }}">
    <header class="note-stage-head">
      <span class="note-stage-no">阶段 {{ forloop.index }}</span>
      <div class="note-stage-name" role="heading" aria-level="2">{{ s.name }}</div>
      <p class="note-stage-desc">{{ s.desc }}</p>
    </header>
    {%- for u in s.posts %}
    {%- assign k = k | plus: 1 %}
    {%- assign note = site.pages | where: "url", u | first %}
    {%- if note %}{% include note-card.html note=note num=k %}{% endif %}
    {%- endfor %}
  </section>
  {%- assign listed = listed | concat: s.posts %}
  {%- endfor %}
  {%- assign others = "" | split: "" %}
  {%- assign all_notes = site.pages | where_exp: "p", "p.summary" | sort: "date" %}
  {%- for n in all_notes %}{% unless listed contains n.url %}{% assign others = others | push: n %}{% endunless %}{% endfor %}
  {%- if others.size > 0 %}
  <section class="note-stage" data-note-stage id="stage-other">
    <header class="note-stage-head"><span class="note-stage-no">其他</span><div class="note-stage-name" role="heading" aria-level="2">尚未排入路线</div></header>
    {%- for note in others %}{% include note-card.html note=note %}{% endfor %}
  </section>
  {%- endif %}
</div>

<p class="tag-empty" data-tag-empty hidden>这个标签下暂时还没有文章。</p>
