/* Site-wide full-text search.
 * Index: /deep-learning/search.json, built by Jekyll (one entry per post,
 * body split into sections at h2/h3). Loaded the first time the search panel opens.
 * Matching is plain case-insensitive substring search, so Chinese needs no tokenizer;
 * space-separated terms must all appear in a post (AND).
 * A snippet click stores the query in sessionStorage; on the target page the first
 * hit in that section is highlighted and scrolled into view.
 */
(function () {
  "use strict";
  var EN = (document.documentElement.lang || "").indexOf("en") === 0;
  var S = EN ? {
    hint: 'Search titles, tags and text of all posts. Separate words with spaces to require all of them.<br>Shortcuts: <kbd>/</kbd> or <kbd>Ctrl</kbd> <kbd>K</kbd> to open, <kbd>↑</kbd> <kbd>↓</kbd> to select, <kbd>Enter</kbd> to open, <kbd>Esc</kbd> to close.',
    loading: "Loading the index…", loadFail: "Failed to load the index; please reload and try again.",
    none: function (q) { return "No posts contain “" + q + "”."; },
    found: function (n, m) { return "<b>" + n + "</b> posts · <b>" + m + "</b> matches"; },
    intro: "Introduction", more: function (k) { return k + " more sections also match"; }, hits: function (k) { return k + " hits"; },
    dialog: "Search all posts", placeholder: "Search all posts…", inputLabel: "Search terms", close: "Close search"
  } : {
    hint: '输入关键词搜索全部文章的标题、标签和正文。中英文都可以；多个词用空格分开，表示同时包含。<br>快捷键：<kbd>/</kbd> 或 <kbd>Ctrl</kbd> <kbd>K</kbd> 打开，<kbd>↑</kbd> <kbd>↓</kbd> 选择，<kbd>Enter</kbd> 打开，<kbd>Esc</kbd> 关闭。',
    loading: "正在加载索引…", loadFail: "索引加载失败，请刷新后重试。",
    none: function (q) { return "没有找到包含“" + q + "”的文章。"; },
    found: function (n, m) { return "找到 <b>" + n + "</b> 篇文章 · 共 <b>" + m + "</b> 处匹配"; },
    intro: "引言", more: function (k) { return "另有 " + k + " 个章节也有匹配"; }, hits: function (k) { return k + " 处"; },
    dialog: "全站搜索", placeholder: "搜索全部文章…", inputLabel: "搜索关键词", close: "关闭搜索"
  };

  var root = document.documentElement;
  var INDEX_URL = (document.body.getAttribute("data-search-index") || "/deep-learning/search.json");
  var JUMP_KEY = "dl-search-jump";
  var MAX_SNIPPETS = 3;

  var index = null;
  var loading = null;
  var overlay, input, statusEl, resultsEl, lastQuery = "";

  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function escapeRe(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function countIn(hay, term) {
    if (!term) return 0;
    var n = 0, i = hay.indexOf(term);
    while (i >= 0) { n += 1; i = hay.indexOf(term, i + term.length); }
    return n;
  }

  function highlight(text, re) {
    return escapeHtml(text).replace(re, "<mark>$1</mark>");
  }

  function loadIndex() {
    if (index) return Promise.resolve(index);
    if (!loading) {
      loading = fetch(INDEX_URL).then(function (r) {
        if (!r.ok) throw new Error(r.status);
        return r.json();
      }).then(function (data) {
        index = data.map(function (p) {
          return {
            title: p.t, url: p.u, cat: p.c, tags: p.g || [],
            lt: p.t.toLowerCase(), lg: (p.g || []).join(" ").toLowerCase(),
            sections: p.s.map(function (s, i) {
              // The first chunk starts with the page h1; drop it so the intro snippet is body text.
              if (i === 0 && s[2].indexOf(p.t) === 0) s[2] = s[2].slice(p.t.length).trim();
              return { id: s[0], head: s[1], text: s[2], lh: s[1].toLowerCase(), lt: s[2].toLowerCase() };
            })
          };
        });
        return index;
      });
      loading.catch(function () { loading = null; });
    }
    return loading;
  }

  function parseTerms(q) {
    var seen = {};
    return q.toLowerCase().split(/\s+/).filter(function (t) {
      if (!t || seen[t]) return false;
      seen[t] = true;
      return true;
    });
  }

  function makeSnippet(sec, terms) {
    var text = sec.text, lower = sec.lt;
    var first = -1, len = 0;
    terms.forEach(function (t) {
      var i = lower.indexOf(t);
      if (i >= 0 && (first < 0 || i < first)) { first = i; len = t.length; }
    });
    var before = 36, total = 120;
    var start = first < 0 ? 0 : Math.max(0, first - before);
    var end = Math.min(text.length, Math.max(start + total, first + len + 40));
    var s = text.slice(start, end);
    return (start > 0 ? "…" : "") + s + (end < text.length ? "…" : "");
  }

  function search(q) {
    var terms = parseTerms(q);
    if (!terms.length || !index) return null;
    var re = new RegExp("(" + terms.map(escapeRe).sort(function (a, b) { return b.length - a.length; }).join("|") + ")", "gi");
    var out = [];
    index.forEach(function (p) {
      var found = {};
      var titleHits = 0, tagHits = 0, hits = 0;
      terms.forEach(function (t) {
        var a = countIn(p.lt, t), b = countIn(p.lg, t);
        titleHits += a; tagHits += b;
        if (a || b) found[t] = true;
      });
      var secs = [];
      p.sections.forEach(function (s, i) {
        var h = 0, b = 0;
        terms.forEach(function (t) {
          var x = countIn(s.lh, t), y = countIn(s.lt, t);
          if (x || y) found[t] = true;
          h += x; b += y;
        });
        hits += h + b;
        if (h + b > 0) secs.push({ s: s, i: i, rank: h * 6 + b });
      });
      if (!terms.every(function (t) { return found[t]; })) return;
      secs.sort(function (a, b) { return b.rank - a.rank || a.i - b.i; });
      var top = secs.slice(0, MAX_SNIPPETS).sort(function (a, b) { return a.i - b.i; });
      out.push({
        p: p,
        hits: hits,
        secCount: secs.length,
        score: titleHits * 40 + tagHits * 15 + secs.reduce(function (acc, x) { return acc + Math.min(x.rank, 12); }, 0),
        snippets: top.map(function (x) { return { s: x.s, text: makeSnippet(x.s, terms) }; })
      });
    });
    out.sort(function (a, b) { return b.score - a.score; });
    return { terms: terms, re: re, results: out };
  }

  function render(q) {
    lastQuery = q;
    if (!q.trim()) {
      statusEl.textContent = "";
      resultsEl.innerHTML = '<p class="search-hint">' + S.hint + '</p>';
      return;
    }
    if (!index) {
      statusEl.textContent = S.loading;
      loadIndex().then(function () { if (lastQuery === q) render(q); }, function () {
        statusEl.textContent = S.loadFail;
      });
      return;
    }
    var r = search(q);
    if (!r || !r.results.length) {
      statusEl.textContent = "";
      resultsEl.innerHTML = '<p class="search-empty">' + S.none(escapeHtml(q.trim())) + '</p>';
      return;
    }
    var total = r.results.reduce(function (a, x) { return a + x.hits; }, 0);
    statusEl.innerHTML = S.found(r.results.length, total);
    var termsAttr = escapeHtml(r.terms.join(" "));
    resultsEl.innerHTML = r.results.map(function (x) {
      var p = x.p;
      var meta = [];
      if (p.cat) meta.push('<span class="search-cat">' + escapeHtml(p.cat) + "</span>");
      p.tags.slice(0, 4).forEach(function (t) { meta.push('<span class="search-tag">' + highlight(t, r.re) + "</span>"); });
      var snips = x.snippets.map(function (sn) {
        var href = p.url + (sn.s.id ? "#" + encodeURIComponent(sn.s.id) : "");
        var head = sn.s.head ? highlight(sn.s.head, r.re) : S.intro;
        return '<a class="search-snippet" href="' + escapeHtml(href) + '" data-search-jump data-head="' + escapeHtml(sn.s.head) + '" data-terms="' + termsAttr + '">' +
          '<span class="search-snippet-head">' + head + "</span>" +
          '<span class="search-snippet-text">' + highlight(sn.text, r.re) + "</span></a>";
      }).join("");
      var more = x.secCount > x.snippets.length ? '<span class="search-more">' + S.more(x.secCount - x.snippets.length) + "</span>" : "";
      return '<article class="search-result">' +
        '<a class="search-result-head" href="' + escapeHtml(p.url) + '">' +
        '<span class="search-result-title">' + highlight(p.title, r.re) + "</span>" +
        '<span class="search-count">' + S.hits(x.hits) + "</span></a>" +
        '<div class="search-result-meta">' + meta.join("") + "</div>" +
        snips + more + "</article>";
    }).join("");
  }

  function build() {
    overlay = document.createElement("div");
    overlay.className = "search-overlay";
    overlay.hidden = true;
    overlay.innerHTML =
      '<div class="search-panel" role="dialog" aria-modal="true" aria-label="' + S.dialog + '">' +
      '<div class="search-bar">' +
      '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5"/></svg>' +
      '<input type="search" placeholder="' + S.placeholder + '" autocomplete="off" spellcheck="false" aria-label="' + S.inputLabel + '" data-search-input>' +
      '<button type="button" class="search-close" aria-label="' + S.close + '" data-search-close><kbd>Esc</kbd></button>' +
      "</div>" +
      '<div class="search-status" data-search-status aria-live="polite"></div>' +
      '<div class="search-results" data-search-results></div>' +
      "</div>";
    document.body.appendChild(overlay);
    input = overlay.querySelector("[data-search-input]");
    statusEl = overlay.querySelector("[data-search-status]");
    resultsEl = overlay.querySelector("[data-search-results]");

    var timer = null;
    input.addEventListener("input", function () {
      clearTimeout(timer);
      timer = setTimeout(function () { render(input.value); }, 120);
    });
    overlay.addEventListener("click", function (e) {
      if (e.target === overlay || e.target.closest("[data-search-close]")) close();
      var jump = e.target.closest("[data-search-jump]");
      if (jump) {
        try {
          sessionStorage.setItem(JUMP_KEY, JSON.stringify({ terms: jump.getAttribute("data-terms").split(" "), head: jump.getAttribute("data-head") }));
        } catch (err) {}
        var url = new URL(jump.href, location.href);
        if (url.pathname === location.pathname) {
          // Same page: no navigation happens, so highlight now.
          e.preventDefault();
          close();
          history.replaceState(null, "", url.hash || location.pathname);
          applyJump();
        }
      }
    });
    overlay.addEventListener("keydown", function (e) {
      if (e.key === "Escape") { e.preventDefault(); close(); return; }
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      var links = Array.prototype.slice.call(resultsEl.querySelectorAll("a"));
      if (!links.length) return;
      e.preventDefault();
      var i = links.indexOf(document.activeElement);
      if (e.key === "ArrowDown") i = i < 0 ? 0 : Math.min(links.length - 1, i + 1);
      else i = i <= 0 ? -1 : i - 1;
      if (i < 0) input.focus(); else { links[i].focus(); links[i].scrollIntoView({ block: "nearest" }); }
    });
    input.addEventListener("keydown", function (e) {
      if (e.key === "Enter") {
        var first = resultsEl.querySelector("a");
        if (first) first.click();
      }
    });
  }

  function open() {
    if (!overlay) build();
    overlay.hidden = false;
    root.classList.add("search-open");
    loadIndex().catch(function () {});
    if (!input.value) render("");
    input.focus();
    input.select();
  }

  function close() {
    if (!overlay || overlay.hidden) return;
    overlay.hidden = true;
    root.classList.remove("search-open");
  }

  document.addEventListener("click", function (e) {
    if (e.target.closest("[data-search-open]")) { e.preventDefault(); open(); }
  });

  document.addEventListener("keydown", function (e) {
    var t = e.target;
    var typing = t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName));
    if ((e.key === "k" || e.key === "K") && (e.metaKey || e.ctrlKey)) { e.preventDefault(); open(); return; }
    if (e.key === "/" && !typing && !e.altKey && !e.metaKey && !e.ctrlKey) { e.preventDefault(); open(); }
  });

  /* ---------- On the target page: highlight the hit ---------- */

  function findHeading(head) {
    var article = document.querySelector("[data-note-article]");
    if (!article) return null;
    if (location.hash) {
      var el = document.getElementById(decodeURIComponent(location.hash.slice(1)));
      if (el) return el;
    }
    if (!head) return article;
    var norm = function (s) { return s.replace(/#\s*$/, "").replace(/\s+/g, " ").trim(); };
    var target = norm(head);
    var hs = article.querySelectorAll("h2, h3");
    for (var i = 0; i < hs.length; i += 1) {
      var txt = hs[i].cloneNode(true);
      var a = txt.querySelector(".note-heading-anchor");
      if (a) a.remove();
      if (norm(txt.textContent) === target) return hs[i];
    }
    return article;
  }

  function markFirst(start, terms) {
    var article = document.querySelector("[data-note-article]");
    var re = new RegExp(terms.map(escapeRe).join("|"), "i");
    var walker = document.createTreeWalker(article, NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) {
        var p = n.parentNode;
        if (!p || p.closest("mjx-container, script, style, svg, .note-heading-anchor, .MathJax")) return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      }
    });
    var started = start === article;
    var node;
    while ((node = walker.nextNode())) {
      if (!started) {
        if (start.contains(node) || (start.compareDocumentPosition(node) & Node.DOCUMENT_POSITION_FOLLOWING)) started = true;
        else continue;
      }
      var m = re.exec(node.nodeValue);
      if (m) {
        var range = document.createRange();
        range.setStart(node, m.index);
        range.setEnd(node, m.index + m[0].length);
        var mark = document.createElement("mark");
        mark.className = "search-hit";
        range.surroundContents(mark);
        return mark;
      }
    }
    return null;
  }

  function applyJump() {
    var data = null;
    try { data = JSON.parse(sessionStorage.getItem(JUMP_KEY) || "null"); sessionStorage.removeItem(JUMP_KEY); } catch (e) {}
    if (!data || !data.terms || !data.terms.length) return;
    var run = function () {
      var start = findHeading(data.head);
      if (!start) return;
      var mark = markFirst(start, data.terms);
      var target = mark || start;
      target.scrollIntoView({ behavior: "auto", block: mark ? "center" : "start" });
      if (mark) setTimeout(function () { mark.classList.add("search-hit--fade"); }, 2600);
    };
    // Wait for MathJax (a deferred script) so marks never land inside a formula and the layout is final.
    var afterLoad = function () {
      var mj = window.MathJax;
      if (mj && mj.startup && mj.startup.promise) mj.startup.promise.then(run, run);
      else setTimeout(run, 50);
    };
    if (document.readyState === "complete") afterLoad();
    else window.addEventListener("load", afterLoad);
  }

  try { if (window.sessionStorage.getItem(JUMP_KEY)) applyJump(); } catch (e) {}
})();
