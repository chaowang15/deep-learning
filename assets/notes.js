(function () {
  // Interface strings: English pages have <html lang="en">.
  const EN = (document.documentElement.lang || "").startsWith("en");
  const S = EN ? {
    vizFail: "The interactive figure failed to load. Check your connection and reload the page.",
    vizLoading: "Loading the interactive figure…",
    copy: "Copy", copyLabel: "Copy code", copied: "Copied", copyFail: "Copy failed; please select the text manually",
    anchor: "Copy link to this section", anchorCopied: "Link to this section copied", anchorShown: "The link is in the address bar"
  } : {
    vizFail: "交互式图加载失败，请检查网络后刷新页面。",
    vizLoading: "正在加载交互式图…",
    copy: "复制", copyLabel: "复制代码", copied: "已复制", copyFail: "复制失败，请手动选择",
    anchor: "复制本节链接", anchorCopied: "已复制本节链接", anchorShown: "链接已显示在地址栏"
  };
  const picker = document.querySelector("[data-theme-picker]");
  if (picker) {
    const toggle = picker.querySelector("[data-theme-toggle]");
    const menu = picker.querySelector("[data-theme-menu]");
    const options = Array.from(picker.querySelectorAll("[data-theme-option]"));

    function markCurrent() {
      const current = document.documentElement.getAttribute("data-theme");
      options.forEach((option) => {
        const on = option.dataset.themeOption === current;
        option.classList.toggle("is-active", on);
        option.setAttribute("aria-checked", String(on));
      });
    }

    function setOpen(open) {
      menu.hidden = !open;
      toggle.setAttribute("aria-expanded", String(open));
      if (open) {
        markCurrent();
        (options.find((o) => o.classList.contains("is-active")) || options[0]).focus();
      }
    }

    toggle.addEventListener("click", (event) => {
      event.stopPropagation();
      setOpen(menu.hidden);
    });

    options.forEach((option) => {
      option.addEventListener("click", () => {
        const theme = option.dataset.themeOption;
        document.documentElement.setAttribute("data-theme", theme);
        try {
          localStorage.setItem("note-theme", theme);
        } catch (e) {}
        markCurrent();
        setOpen(false);
        toggle.focus();
      });
    });

    menu.addEventListener("keydown", (event) => {
      const i = options.indexOf(document.activeElement);
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        const step = event.key === "ArrowDown" ? 1 : -1;
        options[(i + step + options.length) % options.length].focus();
      }
    });

    document.addEventListener("click", (event) => {
      if (!menu.hidden && !picker.contains(event.target)) {
        setOpen(false);
      }
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !menu.hidden) {
        setOpen(false);
        toggle.focus();
      }
    });
  }

  const article = document.querySelector("[data-note-article]");
  const toc = document.querySelector("[data-note-toc]");

  if (!article) {
    return;
  }

  // Interactive visualizations: <div class="viz" data-viz="name"> loads assets/viz/name.js
  // (and assets/viz/viz.css) the first time it comes near the viewport. The script calls
  // NoteViz.define(name, init); init(el) may return a promise. See README「交互式可视化」.
  const vizHosts = Array.from(article.querySelectorAll(".viz[data-viz]"));
  if (vizHosts.length && "IntersectionObserver" in window) {
    const selfSrc = (document.currentScript && document.currentScript.src) || location.href;
    const vizBase = new URL("viz/", selfSrc).href;
    const vizQuery = new URL(selfSrc).search;
    const inits = {};
    const waiting = {};
    const requested = {};
    let cssReady = null;

    function vizFail(el, error) {
      el.classList.remove("is-loading");
      el.classList.add("is-failed");
      const note = el.querySelector(".viz-fallback");
      if (note) {
        note.textContent = S.vizFail;
      }
      if (error) {
        console.error(error);
      }
    }

    function vizStart(el) {
      cssReady
        .then(() => inits[el.dataset.viz](el))
        .then(
          () => {
            el.classList.remove("is-loading");
            el.classList.add("is-ready");
          },
          (error) => vizFail(el, error)
        );
    }

    function vizLoad(name) {
      if (requested[name]) {
        return;
      }
      requested[name] = true;
      if (!cssReady) {
        cssReady = new Promise((resolve) => {
          const link = document.createElement("link");
          link.rel = "stylesheet";
          link.href = `${vizBase}viz.css${vizQuery}`;
          link.onload = link.onerror = resolve;
          document.head.appendChild(link);
        });
      }
      const script = document.createElement("script");
      script.src = `${vizBase}${encodeURIComponent(name)}.js${vizQuery}`;
      script.async = true;
      // onerror: the file is missing; onload without define(): the script threw before registering
      script.onerror = script.onload = () => {
        if (!inits[name]) {
          (waiting[name] || []).forEach((el) => vizFail(el));
          waiting[name] = [];
        }
      };
      document.head.appendChild(script);
    }

    window.NoteViz = {
      define(name, init) {
        inits[name] = init;
        (waiting[name] || []).forEach(vizStart);
        waiting[name] = [];
      }
    };

    const vizObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) {
            return;
          }
          const el = entry.target;
          const name = el.dataset.viz;
          vizObserver.unobserve(el);
          el.classList.add("is-loading");
          const note = el.querySelector(".viz-fallback");
          if (note) {
            note.textContent = S.vizLoading;
          }
          if (inits[name]) {
            vizStart(el);
          } else {
            (waiting[name] = waiting[name] || []).push(el);
            vizLoad(name);
          }
        });
      },
      { rootMargin: "400px 0px" }
    );
    vizHosts.forEach((el) => vizObserver.observe(el));
  }

  const meta = article.querySelector("[data-note-meta]");
  const title = article.querySelector("h1");
  if (meta && title) {
    title.after(meta);
  }

  article.querySelectorAll('a[href^="http://"], a[href^="https://"]').forEach((link) => {
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  });

  const backToTop = document.querySelector("[data-back-to-top]");
  if (backToTop) {
    function updateBackToTop() {
      backToTop.classList.toggle("is-visible", window.scrollY > 520);
    }

    backToTop.addEventListener("click", () => {
      window.scrollTo({ top: 0, behavior: "smooth" });
    });

    updateBackToTop();
    window.addEventListener("scroll", updateBackToTop, { passive: true });
  }

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text);
    }
    return new Promise((resolve, reject) => {
      const area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      try {
        document.execCommand("copy") ? resolve() : reject(new Error("copy failed"));
      } catch (e) {
        reject(e);
      } finally {
        area.remove();
      }
    });
  }

  let toastTimer = null;
  function showToast(message) {
    let toast = document.querySelector(".note-toast");
    if (!toast) {
      toast = document.createElement("div");
      toast.className = "note-toast";
      toast.setAttribute("role", "status");
      toast.setAttribute("aria-live", "polite");
      document.body.appendChild(toast);
    }
    toast.textContent = message;
    toast.classList.add("is-visible");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove("is-visible"), 1600);
  }

  // Line numbers & copy buttons on code blocks
  article.querySelectorAll("pre").forEach((pre) => {
    const code = pre.querySelector("code");
    if (code && !pre.classList.contains("has-linenos")) {
      const lineCount = code.textContent.replace(/\n$/, "").split("\n").length;
      if (lineCount >= 2) {
        const gutter = document.createElement("span");
        gutter.className = "note-code-linenos";
        gutter.setAttribute("aria-hidden", "true");
        let nums = "";
        for (let i = 1; i <= lineCount; i++) {
          nums += (i > 1 ? "\n" : "") + i;
        }
        gutter.textContent = nums;
        pre.classList.add("has-linenos");
        pre.insertBefore(gutter, code);
      }
    }
    const host = pre.closest(".highlight") || pre;
    if (host.querySelector(":scope > .note-copy-btn")) {
      return;
    }
    host.classList.add("note-code-host");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "note-copy-btn";
    button.textContent = S.copy;
    button.setAttribute("aria-label", S.copyLabel);
    button.addEventListener("click", () => {
      const target = pre.querySelector("code") || pre;
      copyText(target.innerText.replace(/\n$/, "")).then(
        () => {
          button.textContent = S.copied;
          button.classList.add("is-done");
          setTimeout(() => {
            button.textContent = S.copy;
            button.classList.remove("is-done");
          }, 1500);
        },
        () => showToast(S.copyFail)
      );
    });
    host.appendChild(button);
  });

  // Reading progress bar
  const progress = document.querySelector("[data-note-progress]");
  if (progress) {
    let ticking = false;
    function updateProgress() {
      ticking = false;
      const max = document.documentElement.scrollHeight - window.innerHeight;
      const ratio = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
      progress.style.transform = `scaleX(${ratio})`;
    }
    window.addEventListener(
      "scroll",
      () => {
        if (!ticking) {
          ticking = true;
          requestAnimationFrame(updateProgress);
        }
      },
      { passive: true }
    );
    window.addEventListener("resize", updateProgress);
    updateProgress();
  }

  const articleImages = Array.from(article.querySelectorAll("img"));
  const zoomableImages = articleImages.filter((image) => !image.closest("a"));
  if (zoomableImages.length) {
    const lightbox = document.createElement("div");
    lightbox.className = "note-lightbox";
    lightbox.setAttribute("role", "dialog");
    lightbox.setAttribute("aria-modal", "true");
    lightbox.setAttribute("aria-label", "Expanded image");
    lightbox.hidden = true;

    const lightboxImage = document.createElement("img");
    const closeButton = document.createElement("button");
    closeButton.className = "note-lightbox-close";
    closeButton.type = "button";
    closeButton.setAttribute("aria-label", "Close expanded image");
    closeButton.textContent = "×";

    lightbox.append(lightboxImage, closeButton);
    document.body.appendChild(lightbox);

    function closeLightbox() {
      lightbox.hidden = true;
      lightbox.classList.remove("is-open");
      lightboxImage.removeAttribute("src");
      lightboxImage.removeAttribute("alt");
      document.body.classList.remove("note-lightbox-open");
    }

    function openLightbox(image) {
      lightboxImage.src = image.currentSrc || image.src;
      lightboxImage.alt = image.alt || "";
      lightbox.hidden = false;
      requestAnimationFrame(() => lightbox.classList.add("is-open"));
      document.body.classList.add("note-lightbox-open");
      closeButton.focus();
    }

    zoomableImages.forEach((image) => {
      image.classList.add("note-zoomable-image");
      image.tabIndex = 0;
      image.setAttribute("role", "button");
      image.setAttribute("aria-label", image.alt ? `Expand image: ${image.alt}` : "Expand image");

      image.addEventListener("click", () => openLightbox(image));
      image.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          openLightbox(image);
        }
      });
    });

    lightbox.addEventListener("click", (event) => {
      if (event.target === lightbox) {
        closeLightbox();
      }
    });

    closeButton.addEventListener("click", closeLightbox);

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !lightbox.hidden) {
        closeLightbox();
      }
    });
  }

  if (!toc) {
    return;
  }

  const headings = Array.from(article.querySelectorAll("h2, h3, h4"));
  const usedIds = new Set();

  function slugify(text) {
    const base = text
      .trim()
      .toLowerCase()
      .replace(/<[^>]+>/g, "")
      .replace(/[`*_~]/g, "")
      .replace(/[^\p{Letter}\p{Number}]+/gu, "-")
      .replace(/^-+|-+$/g, "");
    return base || "section";
  }

  function uniqueId(text) {
    const slug = slugify(text);
    let id = slug;
    let count = 2;
    while (usedIds.has(id) || document.getElementById(id)) {
      id = `${slug}-${count}`;
      count += 1;
    }
    usedIds.add(id);
    return id;
  }

  headings.forEach((heading) => {
    if (!heading.id) {
      heading.id = uniqueId(heading.textContent);
    }

    const link = document.createElement("a");
    link.href = `#${heading.id}`;
    link.textContent = heading.textContent.replace(/\s+/g, " ").trim();
    link.className = `toc-level-${heading.tagName.slice(1)}`;
    toc.appendChild(link);
  });

  // Heading anchor links (added after the TOC text was read)
  article.querySelectorAll("h2[id], h3[id]").forEach((heading) => {
    const anchorLink = document.createElement("a");
    anchorLink.className = "note-heading-anchor";
    anchorLink.href = `#${heading.id}`;
    anchorLink.textContent = "#";
    anchorLink.setAttribute("aria-label", S.anchor);
    anchorLink.title = S.anchor;
    anchorLink.addEventListener("click", (event) => {
      event.preventDefault();
      const url = `${location.origin}${location.pathname}#${encodeURIComponent(heading.id)}`;
      history.replaceState(null, "", `#${encodeURIComponent(heading.id)}`);
      heading.scrollIntoView({ behavior: "smooth", block: "start" });
      copyText(url).then(
        () => showToast(S.anchorCopied),
        () => showToast(S.anchorShown)
      );
    });
    heading.appendChild(anchorLink);
  });

  // Mobile TOC drawer
  const tocOpen = document.querySelector("[data-toc-open]");
  const drawer = document.querySelector("[data-toc-drawer]");
  const mobileToc = document.querySelector("[data-note-toc-mobile]");
  if (tocOpen && drawer && mobileToc && headings.length) {
    toc.querySelectorAll("a").forEach((link) => {
      const copy = link.cloneNode(true);
      copy.addEventListener("click", () => setDrawer(false));
      mobileToc.appendChild(copy);
    });
    tocOpen.hidden = false;
    const closeBtn = drawer.querySelector("[data-toc-close]");

    function setDrawer(open) {
      drawer.hidden = !open;
      tocOpen.setAttribute("aria-expanded", String(open));
      document.body.classList.toggle("note-drawer-open", open);
      if (open) {
        const active = mobileToc.querySelector(".is-active");
        if (active) {
          active.scrollIntoView({ block: "center" });
        }
        closeBtn.focus();
      }
    }

    tocOpen.addEventListener("click", () => setDrawer(true));
    closeBtn.addEventListener("click", () => {
      setDrawer(false);
      tocOpen.focus();
    });
    drawer.addEventListener("click", (event) => {
      if (event.target === drawer) {
        setDrawer(false);
      }
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !drawer.hidden) {
        setDrawer(false);
        tocOpen.focus();
      }
    });

    // Desktop: collapse the sidebar outline into the same button + drawer used on narrow screens
    const collapseBtn = document.querySelector("[data-toc-collapse]");
    const pinBtn = drawer.querySelector("[data-toc-pin]");
    function setCollapsed(collapsed) {
      document.documentElement.toggleAttribute("data-toc-collapsed", collapsed);
      try {
        localStorage.setItem("note-toc-collapsed", collapsed ? "1" : "0");
      } catch (e) {}
    }
    if (collapseBtn) {
      collapseBtn.addEventListener("click", () => {
        setCollapsed(true);
        tocOpen.focus();
      });
    }
    if (pinBtn) {
      pinBtn.addEventListener("click", () => {
        setDrawer(false);
        setCollapsed(false);
      });
    }
  }

  if (!headings.length) {
    const tocPanel = toc.closest(".note-toc");
    if (tocPanel) {
      tocPanel.hidden = true;
    }
    return;
  }

  const links = new Map(
    Array.from(toc.querySelectorAll("a")).map((link) => [
      decodeURIComponent(link.hash.slice(1)),
      link
    ])
  );

  const observer = new IntersectionObserver(
    (entries) => {
      const visible = entries
        .filter((entry) => entry.isIntersecting)
        .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];

      if (!visible) {
        return;
      }

      toc.querySelectorAll("a").forEach((link) => link.classList.remove("is-active"));
      const active = links.get(visible.target.id);
      if (active) {
        active.classList.add("is-active");
      }
      if (mobileToc) {
        mobileToc.querySelectorAll("a").forEach((link) => {
          link.classList.toggle("is-active", decodeURIComponent(link.hash.slice(1)) === visible.target.id);
        });
      }
    },
    { rootMargin: "-20% 0px -65% 0px", threshold: 0.01 }
  );

  headings.forEach((heading) => observer.observe(heading));

  // Wrap Markdown tables in a horizontal scroll container so wide tables scroll cleanly on mobile.
  document.querySelectorAll(".note-article table").forEach((table) => {
    if (table.closest(".note-table-wrap")) return;
    const wrap = document.createElement("div");
    wrap.className = "note-table-wrap";
    table.parentNode.insertBefore(wrap, table);
    wrap.appendChild(table);
  });
})();
