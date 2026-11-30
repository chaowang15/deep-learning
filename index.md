---
layout: note
title: "Deep Learning 技术博客"
description: "Deep learning technical blog: math foundations, generative models, Transformers and code."
tag_panel: true
---

# Deep Learning 技术博客

<p class="note-index-intro">
  这是我的深度学习技术博客，内容集中在数学基础、生成模型、Transformer 架构和代码实现细节。文章按从基础到前沿的顺序分成几个大类，从上往下读最连贯；也可以用标签按主题筛选。
</p>

<div class="search-trigger-wrap">
  <button type="button" class="search-trigger search-trigger--inline" data-search-open><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5"/></svg><span>搜索全部文章…</span><kbd>/</kbd></button>
</div>

<div class="tag-bar">
  {% include recent-posts.html compact=true limit=4 %}
  {% include category-nav.html row=true %}
  {% include tag-filters.html %}
</div>

<div class="tag-status" data-tag-status hidden>
  <span><span data-tag-status-kind>标签</span> <b class="tag-status-name" data-tag-status-name></b> · <span data-tag-status-count></span> 篇</span>
  <button type="button" class="tag-status-clear" data-filter="" data-filter-clear>清除筛选 ×</button>
</div>

<div class="note-index-list" data-note-list>
  {%- assign listed = "" | split: "" %}
  {%- for s in site.data.series %}
  <section class="note-stage" data-note-stage id="stage-{{ forloop.index }}">
    <header class="note-stage-head">
      <div class="note-stage-name" role="heading" aria-level="2">{{ s.name }}</div>
      <p class="note-stage-desc">{{ s.desc }}</p>
    </header>
    {%- for u in s.posts %}
    {%- assign note = site.pages | where: "url", u | first %}
    {%- if note %}{% include note-card.html note=note %}{% endif %}
    {%- endfor %}
  </section>
  {%- assign listed = listed | concat: s.posts %}
  {%- endfor %}
  {%- assign others = "" | split: "" %}
  {%- assign all_notes = site.pages | where_exp: "p", "p.summary" | sort: "date" %}
  {%- for n in all_notes %}{% unless listed contains n.url %}{% assign others = others | push: n %}{% endunless %}{% endfor %}
  {%- if others.size > 0 %}
  <section class="note-stage" data-note-stage id="stage-other">
    <header class="note-stage-head"><div class="note-stage-name" role="heading" aria-level="2">其他</div></header>
    {%- for note in others %}{% include note-card.html note=note %}{% endfor %}
  </section>
  {%- endif %}
</div>

<p class="tag-empty" data-tag-empty hidden>这个标签下暂时还没有文章。</p>
