/* 四种归一化的对比（nn-basics 第 10.1 节）。
   把 B×C×H×W 的张量画成 B 个“通道 × 位置”的小方阵（H、W 展平成一轴，同 GroupNorm 论文图 2），
   同一种颜色 = 共用一组均值和方差；悬停或点一个格子，高亮和它共享统计量的全部元素，
   并在下方显示这一组数归一化前后的分布。 */
(function () {
  "use strict";

  // 界面语言跟随页面：英文页是 <html lang="en">
  const EN = (document.documentElement.lang || "").toLowerCase().startsWith("en");
  const tr = (zh, en) => (EN ? en : zh);

  const MODES = {
    bn: { name: "BatchNorm", short: "BN" },
    ln: { name: "LayerNorm", short: "LN" },
    in: { name: "InstanceNorm", short: "IN" },
    gn: { name: "GroupNorm", short: "GN" }
  };
  const EPS = 1e-5;

  function divisors(n) {
    const out = [];
    for (let i = 1; i <= n; i++) if (n % i === 0) out.push(i);
    return out;
  }

  // 每个元素的数值只由 (n, c, p) 决定，改 B、C 时已有的格子数值不变
  function hash(a, b, c) {
    let h = Math.imul(a + 1, 0x9e3779b1) ^ Math.imul(b + 7, 0x85ebca6b) ^ Math.imul(c + 13, 0xc2b2ae35);
    h ^= h >>> 15;
    h = Math.imul(h, 0x2c1b3c6d);
    h ^= h >>> 12;
    return (h >>> 0) / 4294967296;
  }

  function gauss(n, c, p) {
    const u = Math.max(1e-9, hash(n, c, p));
    const v = hash(n + 101, c + 7, p + 3);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // 不同通道的均值、尺度不同，不同样本整体偏移不同：这样四种归一化的差别在数值上也看得出来
  function value(n, c, p) {
    const mu = ((c % 5) - 2) * 0.9 + 0.6;
    const sd = 0.5 + 0.3 * (c % 3);
    const shift = ((n % 4) - 1.5) * 0.6;
    return mu + shift + sd * gauss(n, c, p);
  }

  function esc(text) {
    return String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  }

  function fmt(x, digits) {
    const d = digits === undefined ? 2 : digits;
    const s = x.toFixed(d);
    return s === `-${(0).toFixed(d)}` ? (0).toFixed(d) : s.replace("-", "−");
  }

  function init(root) {
    const state = { mode: "gn", B: 4, C: 6, G: 2, HW: 3, hover: null, pin: null };
    root.classList.add("nv");
    root.innerHTML = `
      <div class="nv-top">
        <div class="viz-seg" role="tablist" aria-label="${tr("归一化方法", "Normalization method")}">
          ${Object.entries(MODES).map(([k, m]) => `<button type="button" role="tab" data-mode="${k}"><span class="nv-long">${m.name}</span><span class="nv-short">${m.short}</span></button>`).join("")}
        </div>
        <div class="nv-sliders">
          <label>B <input type="range" min="1" max="6" step="1" data-k="B"><output data-o="B"></output></label>
          <label>C <input type="range" min="2" max="12" step="1" data-k="C"><output data-o="C"></output></label>
          <label>H = W <input type="range" min="2" max="4" step="1" data-k="HW"><output data-o="HW"></output></label>
          <label class="nv-g">${tr("组数 G", "Groups G")} <input type="range" min="0" max="5" step="1" data-k="G"><output data-o="G"></output></label>
        </div>
      </div>
      <div class="nv-tensor">
        <div class="nv-tensor-head"><span class="nv-title"></span><span class="nv-hint">${tr("同一种颜色 = 共用一组均值和方差。悬停或点一个格子，看哪些元素和它一起统计。", "Same color = one shared mean and variance. Hover over or click a cell to see which elements are normalized together with it.")}</span></div>
        <div class="nv-panels"></div>
        <div class="nv-status" aria-live="polite"></div>
      </div>
      <div class="nv-bottom">
        <div class="nv-cube-wrap"><svg class="nv-cube" viewBox="0 0 240 190" aria-hidden="true"></svg><div class="nv-cube-cap">${tr("高亮的是当前这一组在张量中的位置", "Highlighted: the current group in the tensor")}</div></div>
        <dl class="nv-stats"></dl>
        <div class="nv-demo"></div>
      </div>`;

    const panels = root.querySelector(".nv-panels");
    const status = root.querySelector(".nv-status");
    const cube = root.querySelector(".nv-cube");
    const stats = root.querySelector(".nv-stats");
    const demo = root.querySelector(".nv-demo");
    const title = root.querySelector(".nv-title");
    let cells = [];

    function groupsPerSample() {
      return { bn: 0, ln: 1, in: state.C, gn: state.G }[state.mode];
    }

    // 元素 (n, c) 属于哪一组统计量（H、W 方向总是一起统计）
    function groupOf(n, c) {
      const C = state.C;
      switch (state.mode) {
        case "bn": return c;
        case "ln": return n;
        case "in": return n * C + c;
        default: return n * state.G + Math.floor(c / (C / state.G));
      }
    }

    function groupCount() {
      return { bn: state.C, ln: state.B, in: state.B * state.C, gn: state.B * state.G }[state.mode];
    }

    // 一组覆盖的范围：[n0, n1) × [c0, c1) × 全部位置
    function groupBox(g) {
      const { B, C, G } = state;
      switch (state.mode) {
        case "bn": return { n0: 0, n1: B, c0: g, c1: g + 1 };
        case "ln": return { n0: g, n1: g + 1, c0: 0, c1: C };
        case "in": return { n0: Math.floor(g / C), n1: Math.floor(g / C) + 1, c0: g % C, c1: (g % C) + 1 };
        default: {
          const per = C / G;
          const n = Math.floor(g / G);
          const k = g % G;
          return { n0: n, n1: n + 1, c0: k * per, c1: (k + 1) * per };
        }
      }
    }

    function groupValues(g) {
      const box = groupBox(g);
      const P = state.HW * state.HW;
      const vals = [];
      for (let n = box.n0; n < box.n1; n++) for (let c = box.c0; c < box.c1; c++) for (let p = 0; p < P; p++) vals.push(value(n, c, p));
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      const v = vals.reduce((a, b) => a + (b - mean) * (b - mean), 0) / vals.length;
      return { vals, mean, var: v };
    }

    function isDark() {
      return document.documentElement.getAttribute("data-theme") === "dark";
    }

    // 组的颜色：按组号用黄金角取色相，相邻的组颜色差别大
    function groupColor(g, strong) {
      const hue = (205 + g * 137.508) % 360;
      if (isDark()) return strong ? `hsl(${hue} 75% 66%)` : `hsl(${hue} 45% 42%)`;
      return strong ? `hsl(${hue} 70% 45%)` : `hsl(${hue} 65% 80%)`;
    }

    function cellSize() {
      const P = state.HW * state.HW;
      const avail = panels.clientWidth || 700;
      const narrow = avail < 520;
      let cs = P <= 4 ? 22 : P <= 9 ? 17 : 13;
      if (narrow) cs = Math.min(cs, Math.floor((avail / 2 - 34) / P));
      return Math.max(9, cs);
    }

    function renderPanels() {
      const { B, C, HW } = state;
      const P = HW * HW;
      const cs = cellSize();
      const lw = 26;
      const top = 18;
      const w = lw + P * cs + 2;
      const h = top + C * cs + 16;
      let html = "";
      for (let n = 0; n < B; n++) {
        let s = `<text class="nv-ptitle" x="${lw}" y="12">${tr("样本", "Sample")} ${n + 1}</text>`;
        for (let c = 0; c < C; c++) {
          s += `<text class="nv-clabel" x="${lw - 5}" y="${top + c * cs + cs / 2 + 4}" text-anchor="end">c${c + 1}</text>`;
          for (let p = 0; p < P; p++) {
            s += `<rect class="nv-cell" data-n="${n}" data-c="${c}" data-p="${p}" x="${lw + p * cs}" y="${top + c * cs}" width="${cs}" height="${cs}" rx="2"/>`;
          }
        }
        s += `<text class="nv-plabel" x="${lw + (P * cs) / 2}" y="${h - 3}" text-anchor="middle">H·W = ${P}</text>`;
        html += `<svg class="nv-panel" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img" aria-label="${tr(`样本 ${n + 1}：${C} 个通道 × ${P} 个位置`, `Sample ${n + 1}: ${C} channels × ${P} positions`)}">${s}</svg>`;
      }
      panels.innerHTML = html;
      cells = Array.from(panels.querySelectorAll(".nv-cell")).map((el) => ({
        el,
        n: Number(el.dataset.n),
        c: Number(el.dataset.c),
        p: Number(el.dataset.p)
      }));
    }

    function activeGroup() {
      const t = state.hover || state.pin;
      return t ? groupOf(t.n, t.c) : null;
    }

    function paint() {
      const g0 = activeGroup();
      cells.forEach((cell) => {
        const g = groupOf(cell.n, cell.c);
        const on = g0 === null || g === g0;
        cell.el.style.fill = groupColor(g, g0 !== null && g === g0);
        cell.el.classList.toggle("is-dim", !on);
        cell.el.classList.toggle("is-on", g0 !== null && g === g0);
        const t = state.hover || state.pin;
        cell.el.classList.toggle("is-cur", !!t && t.n === cell.n && t.c === cell.c && t.p === cell.p);
      });
      renderCube(g0 === null ? groupOf(0, 0) : g0);
      renderDemo(g0 === null ? groupOf(0, 0) : g0, g0 === null);
      renderStatus();
    }

    function renderStatus() {
      const t = state.hover || state.pin;
      if (!t) {
        const k = groupCount();
        status.innerHTML = `<span class="nv-muted">${tr(`一共 ${k} 组统计量。`, `${k} ${k === 1 ? "set" : "sets"} of statistics in total.`)}</span>`;
        return;
      }
      const g = groupOf(t.n, t.c);
      const st = groupValues(g);
      const x = value(t.n, t.c, t.p);
      const xh = (x - st.mean) / Math.sqrt(st.var + EPS);
      const hh = Math.floor(t.p / state.HW);
      const ww = t.p % state.HW;
      const pinned = state.pin && !state.hover;
      status.innerHTML = tr(
        `${pinned ? "已选中" : "悬停"}：样本 ${t.n + 1}，通道 c${t.c + 1}，位置 (${hh + 1}, ${ww + 1})：x = ${fmt(x)}，归一化后 x̂ = ${fmt(xh)}。它所在的组共 ${st.vals.length} 个元素。`,
        `${pinned ? "Selected" : "Hover"}: sample ${t.n + 1}, channel c${t.c + 1}, position (${hh + 1}, ${ww + 1}): x = ${fmt(x)}, normalized x̂ = ${fmt(xh)}. Its group has ${st.vals.length} elements.`
      );
    }

    // ---------- 等轴测的小立方体（GroupNorm 论文图 2 的画法） ----------
    function renderCube(g) {
      const { B, C } = state;
      const W = 240;
      const H = 190;
      const ox = 22;
      const oy = 160;
      const zH = 98;
      const un = Math.min(26, 128 / B);
      const uc = Math.min(13, 76 / C);
      const dc = [uc * 0.86, -uc * 0.62];
      const pt = (n, c, z) => [ox + n * un + c * dc[0], oy + c * dc[1] - z * zH];
      const poly = (pts, cls, style) => `<polygon class="${cls}" points="${pts.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ")}"${style ? ` style="${style}"` : ""}/>`;
      const faces = (b, cls, style) =>
        poly([pt(b.n0, b.c0, 0), pt(b.n1, b.c0, 0), pt(b.n1, b.c0, 1), pt(b.n0, b.c0, 1)], `${cls} nv-f-front`, style) +
        poly([pt(b.n0, b.c0, 1), pt(b.n1, b.c0, 1), pt(b.n1, b.c1, 1), pt(b.n0, b.c1, 1)], `${cls} nv-f-top`, style) +
        poly([pt(b.n1, b.c0, 0), pt(b.n1, b.c1, 0), pt(b.n1, b.c1, 1), pt(b.n1, b.c0, 1)], `${cls} nv-f-side`, style);
      const all = { n0: 0, n1: B, c0: 0, c1: C };
      let s = faces(all, "nv-cube-face");
      // 网格线：正面按 N 分，顶面按 N、C 分
      for (let n = 1; n < B; n++) {
        const a = pt(n, 0, 0);
        const b = pt(n, 0, 1);
        const c = pt(n, C, 1);
        s += `<path class="nv-cube-grid" d="M${a[0]},${a[1]}L${b[0]},${b[1]}L${c[0]},${c[1]}"/>`;
      }
      for (let c = 1; c < C; c++) {
        const a = pt(0, c, 1);
        const b = pt(B, c, 1);
        const d = pt(B, c, 0);
        s += `<path class="nv-cube-grid" d="M${a[0]},${a[1]}L${b[0]},${b[1]}L${d[0]},${d[1]}"/>`;
      }
      const box = groupBox(g);
      s += faces(box, "nv-cube-hl", `--hl:${groupColor(g, true)}`);
      const l1 = pt(B / 2, 0, 0);
      const l2 = pt(B, C / 2, 0);
      const l3 = pt(0, 0, 0.5);
      s += `<text class="nv-axis" x="${l1[0]}" y="${l1[1] + 16}" text-anchor="middle">${tr(`N（B = ${B}）`, `N (B = ${B})`)}</text>`;
      s += `<text class="nv-axis" x="${l2[0] + 8}" y="${l2[1] + 12}">C = ${C}</text>`;
      s += `<text class="nv-axis" x="${l3[0] - 6}" y="${l3[1]}" text-anchor="end" transform="rotate(-90 ${l3[0] - 6} ${l3[1]})" dy="0">H, W</text>`;
      cube.setAttribute("viewBox", `0 0 ${W} ${H}`);
      cube.innerHTML = s;
    }

    // ---------- 统计量的信息 ----------
    function renderStats() {
      const { B, C, G, HW } = state;
      const P = HW * HW;
      const per = { bn: B * P, ln: C * P, in: P, gn: (C / G) * P }[state.mode];
      const perF = { bn: `B·H·W = ${B}×${P}`, ln: `C·H·W = ${C}×${P}`, in: `H·W = ${P}`, gn: `(C/G)·H·W = ${C / G}×${P}` }[state.mode];
      const cntF = { bn: `C = ${C}`, ln: `B = ${B}`, in: `B·C = ${B}×${C}`, gn: `B·G = ${B}×${G}` }[state.mode];
      const dims = { bn: "x.mean(dim=(0, 2, 3))", ln: "x.mean(dim=(1, 2, 3))", in: "x.mean(dim=(2, 3))", gn: "x.view(B, G, -1).mean(-1)" }[state.mode];
      const mod = { bn: `nn.BatchNorm2d(${C})`, ln: `nn.LayerNorm([${C}, ${HW}, ${HW}])`, in: `nn.InstanceNorm2d(${C})`, gn: `nn.GroupNorm(${G}, ${C})` }[state.mode];
      const perChannel = tr(`每个通道一对，共 ${C} 对`, `one pair per channel, ${C} pairs`);
      const affine = {
        bn: perChannel,
        ln: tr(`每个元素位置一对，共 ${C * P} 对`, `one pair per element position, ${C * P} pairs`),
        in: tr("默认 affine=False，没有", "none (affine=False by default)"),
        gn: perChannel
      }[state.mode];
      const batch = state.mode === "bn";
      const yes = tr("是", "Yes");
      const no = tr("否", "No");
      let special = "";
      if (state.mode === "gn" && G === 1) special = tr("G = 1：整个样本一组，等于 LayerNorm。", "G = 1: the whole sample is one group, the same as LayerNorm.");
      if (state.mode === "gn" && G === C) special = tr("G = C：每个通道一组，等于 InstanceNorm。", "G = C: each channel is one group, the same as InstanceNorm.");
      if (state.mode === "bn" && B === 1) special = tr("B = 1：每个通道只用一张图的 H·W 个值统计，统计量很不准。", "B = 1: each channel uses only the H·W values of a single image, so the statistics are very inaccurate.");
      stats.innerHTML = `
        <div><dt>${tr("统计量的组数", "Stat groups")}</dt><dd><b>${groupCount()}</b><span class="nv-f">${cntF}</span></dd></div>
        <div><dt>${tr("每组的元素数", "Group size")}</dt><dd><b>${per}</b><span class="nv-f">${perF}</span></dd></div>
        <div><dt>${tr("依赖 batch", "Depends on batch")}</dt><dd><span class="nv-pill ${batch ? "is-bad" : "is-good"}">${batch ? yes : no}</span>${batch ? tr("统计跨越不同样本", "statistics span samples") : tr("每个样本单独统计", "each sample on its own")}</dd></div>
        <div><dt>${tr("训练推理一致", "Train = eval")}</dt><dd><span class="nv-pill ${batch ? "is-bad" : "is-good"}">${batch ? no : yes}</span>${batch ? tr("推理改用 running 统计量", "eval uses running statistics") : tr("推理时照样现算", "also computed on the fly")}</dd></div>
        <div><dt>${tr("均值怎么算", "Mean")}</dt><dd><code>${dims}</code></dd></div>
        <div><dt>PyTorch</dt><dd><code>${mod}</code></dd></div>
        <div><dt>${tr("γ、β", "γ, β")}</dt><dd>${affine}</dd></div>
        ${special ? `<div class="nv-special">${special}</div>` : ""}`;
    }

    // ---------- 数值演示：这一组数归一化前后 ----------
    function strip(vals, lo, hi, mean, sd, cls) {
      const W = 300;
      const x = (v) => 12 + ((v - lo) / (hi - lo)) * (W - 24);
      let s = `<line class="nv-axisline" x1="12" x2="${W - 12}" y1="30" y2="30"/>`;
      s += `<rect class="nv-band ${cls}" x="${x(mean - sd)}" y="14" width="${Math.max(1, x(mean + sd) - x(mean - sd))}" height="32" rx="3"/>`;
      s += `<line class="nv-meanline" x1="${x(mean)}" x2="${x(mean)}" y1="10" y2="50"/>`;
      vals.forEach((v, i) => {
        const jitter = ((i * 7) % 5) - 2;
        s += `<circle class="nv-dot ${cls}" cx="${x(v).toFixed(1)}" cy="${30 + jitter * 3}" r="3.2"/>`;
      });
      const ticks = [lo, (lo + hi) / 2, hi];
      ticks.forEach((t) => {
        s += `<text class="nv-tick" x="${x(t)}" y="62" text-anchor="middle">${fmt(t, 1)}</text>`;
      });
      return `<svg class="nv-strip" viewBox="0 0 ${W} 66" aria-hidden="true">${s}</svg>`;
    }

    function renderDemo(g, isDefault) {
      const st = groupValues(g);
      const sd = Math.sqrt(st.var);
      const norm = st.vals.map((v) => (v - st.mean) / Math.sqrt(st.var + EPS));
      const nm = norm.reduce((a, b) => a + b, 0) / norm.length;
      const nv = norm.reduce((a, b) => a + (b - nm) * (b - nm), 0) / norm.length;
      const lo = Math.floor(Math.min(...st.vals) - 0.3);
      const hi = Math.ceil(Math.max(...st.vals) + 0.3);
      const color = groupColor(g, true);
      demo.style.setProperty("--grp", color);
      demo.innerHTML = `
        <div class="nv-demo-head"><span class="nv-swatch"></span>${tr(
          `${isDefault ? "示例：第一组" : "当前这一组"}的 ${st.vals.length} 个数${isDefault ? "<span class=\"nv-muted\">（点一个格子换一组）</span>" : ""}`,
          `${isDefault ? `Example: the ${st.vals.length} numbers of the first group` : `The ${st.vals.length} numbers of the current group`}${isDefault ? "<span class=\"nv-muted\">(click a cell to pick another)</span>" : ""}`
        )}</div>
        <div class="nv-row"><div class="nv-row-label">${tr("归一化前", "Before")}<span>${tr(`μ = ${fmt(st.mean)}，σ² = ${fmt(st.var)}`, `μ = ${fmt(st.mean)}, σ² = ${fmt(st.var)}`)}</span></div>${strip(st.vals, lo, hi, st.mean, sd, "is-raw")}</div>
        <div class="nv-row"><div class="nv-row-label">${tr("归一化后", "After")}<span>${tr(`均值 ${fmt(nm)}，方差 ${fmt(nv)}`, `mean ${fmt(nm)}, variance ${fmt(nv)}`)}</span></div>${strip(norm, -3, 3, 0, 1, "is-norm")}</div>
        <p class="nv-note">${tr(
          "x̂ = (x − μ) / √(σ² + ε)，ε = 10⁻⁵；之后再乘 γ、加 β（初始为 1 和 0）。竖线是均值，色带是 ±1 个标准差。",
          "x̂ = (x − μ) / √(σ² + ε), ε = 10⁻⁵; then multiply by γ and add β (initially 1 and 0). The vertical line is the mean, the band is ±1 standard deviation."
        )}</p>`;
    }

    function syncControls() {
      root.querySelectorAll("[data-mode]").forEach((b) => {
        const on = b.dataset.mode === state.mode;
        b.classList.toggle("is-on", on);
        b.setAttribute("aria-selected", String(on));
      });
      const divs = divisors(state.C);
      if (divs.indexOf(state.G) < 0) state.G = divs[Math.min(1, divs.length - 1)];
      const gIn = root.querySelector('[data-k="G"]');
      gIn.max = String(divs.length - 1);
      gIn.value = String(divs.indexOf(state.G));
      root.querySelector('[data-k="B"]').value = String(state.B);
      root.querySelector('[data-k="C"]').value = String(state.C);
      root.querySelector('[data-k="HW"]').value = String(state.HW);
      root.querySelector('[data-o="B"]').textContent = state.B;
      root.querySelector('[data-o="C"]').textContent = state.C;
      root.querySelector('[data-o="HW"]').textContent = state.HW;
      root.querySelector('[data-o="G"]').textContent = state.G;
      root.querySelector(".nv-g").hidden = state.mode !== "gn";
      const P = state.HW * state.HW;
      const shape = `B × C × H × W = ${state.B} × ${state.C} × ${state.HW} × ${state.HW}`;
      title.innerHTML = tr(
        `张量 x：${shape}<span class="nv-muted">（H、W 展平成一轴，共 ${P} 个位置）</span>`,
        `Tensor x: ${shape} <span class="nv-muted">(H, W flattened into one axis, ${P} positions)</span>`
      );
    }

    function rerender(rebuild) {
      syncControls();
      if (rebuild) renderPanels();
      if (state.pin && (state.pin.n >= state.B || state.pin.c >= state.C || state.pin.p >= state.HW * state.HW)) state.pin = null;
      state.hover = null;
      renderStats();
      paint();
    }

    function cellFrom(target) {
      const el = target.closest && target.closest(".nv-cell");
      return el ? { n: Number(el.dataset.n), c: Number(el.dataset.c), p: Number(el.dataset.p) } : null;
    }

    panels.addEventListener("pointerover", (event) => {
      if (event.pointerType === "touch") return;
      const c = cellFrom(event.target);
      if (c) {
        state.hover = c;
        paint();
      }
    });
    panels.addEventListener("pointerleave", () => {
      if (state.hover) {
        state.hover = null;
        paint();
      }
    });
    panels.addEventListener("click", (event) => {
      const c = cellFrom(event.target);
      if (!c) return;
      const same = state.pin && state.pin.n === c.n && state.pin.c === c.c && state.pin.p === c.p;
      state.pin = same ? null : c;
      state.hover = null;
      paint();
    });

    root.addEventListener("click", (event) => {
      const b = event.target.closest("[data-mode]");
      if (!b) return;
      state.mode = b.dataset.mode;
      rerender(false);
    });

    root.addEventListener("input", (event) => {
      const k = event.target.dataset.k;
      if (!k) return;
      const v = Number(event.target.value);
      if (k === "G") state.G = divisors(state.C)[v];
      else state[k] = v;
      rerender(k !== "G");
    });

    // 主题切换时重新取色
    new MutationObserver(() => paint()).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

    // 宽度变化较大时重排方阵（放到下一帧，避免在 ResizeObserver 回调里改变自身尺寸）
    let lastWidth = 0;
    new ResizeObserver(() => {
      requestAnimationFrame(() => {
        const w = panels.clientWidth;
        if (Math.abs(w - lastWidth) > 20) {
          lastWidth = w;
          renderPanels();
          paint();
        }
      });
    }).observe(panels);

    rerender(true);
  }

  window.NoteViz.define("norm", init);
})();
