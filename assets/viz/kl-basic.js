/* KL 散度的定义：逐点贡献 p(x) log(p(x)/q(x)) 的面积（math-foundation 第 7.2.1 节）。
   P 固定，可选单峰或双峰；Q 可选单峰或双峰，并可平移（拖动上图或滑块）和缩放宽度。
   上图画 p、q，下图画逐点贡献，曲线与 0 线围成的净面积就是 KL(P‖Q)。 */
(function () {
  "use strict";

  const EN = (document.documentElement.lang || "").toLowerCase().startsWith("en");
  const tr = (zh, en) => (EN ? en : zh);

  const SVG_NS = "http://www.w3.org/2000/svg";
  const X_MIN = -6;
  const X_MAX = 6;
  const N_GRID = 600;
  const DX = (X_MAX - X_MIN) / N_GRID;
  const MU_MAX = 3.5;
  const S_MIN = 0.4;
  const S_MAX = 2.5;
  const LOG_SQRT_2PI = 0.5 * Math.log(2 * Math.PI);

  // 每种形状给出标准位置、标准宽度下的对数密度；Q 在此基础上平移和缩放
  const SHAPES = [
    { id: "uni", label: tr("单峰", "Unimodal"), comps: [[1, 0, 1]] },
    { id: "bi", label: tr("双峰", "Bimodal"), comps: [[0.5, -1.6, 0.55], [0.5, 1.6, 0.55]] }
  ];

  function logMix(comps, x) {
    let m = -Infinity;
    const terms = comps.map(([w, mu, sd]) => {
      const z = (x - mu) / sd;
      const t = Math.log(w) - 0.5 * z * z - Math.log(sd) - LOG_SQRT_2PI;
      if (t > m) m = t;
      return t;
    });
    let sum = 0;
    for (const t of terms) sum += Math.exp(t - m);
    return m + Math.log(sum);
  }

  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (k === "class") el.className = v;
        else if (k === "text") el.textContent = v;
        else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
        else if (v != null && v !== false) el.setAttribute(k, v === true ? "" : String(v));
      }
    }
    for (const c of children) {
      if (c != null) el.append(typeof c === "string" ? document.createTextNode(c) : c);
    }
    return el;
  }

  function s(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v != null) el.setAttribute(k, String(v));
      }
    }
    return el;
  }

  function init(root) {
    let pShape = 1;
    let qShape = 0;
    let mu = 0.8;
    let sc = 1.0;

    const W = 720;
    const PAD_L = 60;
    const PAD_R = 18;
    const TOP_Y0 = 14;
    const TOP_H = 180;
    const GAP = 30;
    const BOT_Y0 = TOP_Y0 + TOP_H + GAP;
    const BOT_H = 150;
    const H = BOT_Y0 + BOT_H + 26;
    const PW = W - PAD_L - PAD_R;

    const toX = (x) => PAD_L + ((x - X_MIN) / (X_MAX - X_MIN)) * PW;
    const fromX = (px) => X_MIN + ((px - PAD_L) / PW) * (X_MAX - X_MIN);

    // --- Toolbar ---
    function seg(label, getIdx, setIdx) {
      const btns = SHAPES.map((shape, idx) =>
        h("button", { type: "button", onClick: () => { setIdx(idx); render(); } }, shape.label)
      );
      const group = h("div", { class: "viz-seg", role: "group", "aria-label": label }, ...btns);
      const sync = () => btns.forEach((b, i) => b.classList.toggle("is-on", i === getIdx()));
      return { el: h("div", { class: "klb-pick" }, h("span", { class: "klb-pick-label", text: label }), group), sync };
    }
    const pSeg = seg(tr("P 的形状", "Shape of P"), () => pShape, (i) => { pShape = i; });
    const qSeg = seg(tr("Q 的形状", "Shape of Q"), () => qShape, (i) => { qShape = i; });
    const btnMatch = h("button", {
      type: "button",
      class: "viz-btn",
      text: tr("让 Q 与 P 重合", "Make Q equal P"),
      onClick: () => {
        qShape = pShape;
        mu = 0;
        sc = 1;
        render();
      }
    });
    const topBar = h("div", { class: "kl-top" },
      h("div", { class: "klb-picks" }, pSeg.el, qSeg.el), btnMatch);

    // --- SVG ---
    const svg = s("svg", {
      class: "kl-svg klb-svg",
      viewBox: `0 0 ${W} ${H}`,
      role: "img",
      "aria-label": tr("KL 散度交互图：上图是 p 和 q，下图是逐点贡献 p log(p/q)", "Interactive KL divergence: p and q on top, pointwise term p log(p/q) below")
    });
    const gGrid = s("g", { class: "kl-grid" });
    const gAxis = s("g", { class: "klb-axis" });
    for (let x = -6; x <= 6; x += 2) {
      const px = toX(x);
      gGrid.append(s("line", { x1: px, y1: TOP_Y0, x2: px, y2: TOP_Y0 + TOP_H }));
      gGrid.append(s("line", { x1: px, y1: BOT_Y0, x2: px, y2: BOT_Y0 + BOT_H }));
      const t = s("text", { x: px, y: BOT_Y0 + BOT_H + 18, "text-anchor": "middle" });
      t.textContent = String(x);
      gAxis.append(t);
    }
    gGrid.append(s("line", { x1: PAD_L, y1: TOP_Y0 + TOP_H, x2: W - PAD_R, y2: TOP_Y0 + TOP_H, class: "kl-axis-base" }));
    const zeroLine = s("line", { x1: PAD_L, x2: W - PAD_R, class: "kl-axis-base" });
    gGrid.append(zeroLine);

    const topLabels = [0, 0.5, 1].map((f) => {
      const t = s("text", { x: PAD_L - 8, y: TOP_Y0 + (1 - f) * TOP_H + 4, "text-anchor": "end" });
      gAxis.append(t);
      return { f, el: t };
    });
    const botTop = s("text", { x: PAD_L - 8, "text-anchor": "end" });
    const botZero = s("text", { x: PAD_L - 8, "text-anchor": "end" });
    const botLow = s("text", { x: PAD_L - 8, "text-anchor": "end" });
    gAxis.append(botTop, botZero, botLow);
    const topTitle = s("text", { x: PAD_L + 6, y: TOP_Y0 + 14, class: "klb-title" });
    topTitle.textContent = tr("密度 p(x) 与 q(x)", "Densities p(x) and q(x)");
    const botTitle = s("text", { x: PAD_L + 6, y: BOT_Y0 + 14, class: "klb-title" });
    botTitle.textContent = tr("逐点贡献 p(x) log(p(x)/q(x))", "Pointwise term p(x) log(p(x)/q(x))");
    gAxis.append(topTitle, botTitle);

    const pFill = s("path", { class: "kl-p-fill" });
    const pLine = s("path", { class: "kl-p-line" });
    const qFill = s("path", { class: "kl-q-fill" });
    const qLine = s("path", { class: "kl-q-line" });
    const posFill = s("path", { class: "klb-pos-fill" });
    const negFill = s("path", { class: "klb-neg-fill" });
    const fLine = s("path", { class: "klb-f-line" });
    const clipTop = s("clipPath", { id: "klb-clip-top-" + Math.random().toString(36).slice(2) });
    clipTop.append(s("rect", { x: PAD_L, y: TOP_Y0, width: PW, height: TOP_H }));
    const gTop = s("g", { "clip-path": `url(#${clipTop.id})` });
    gTop.append(pFill, qFill, pLine, qLine);
    svg.append(s("defs"), gGrid, gTop, posFill, negFill, fLine, gAxis);
    svg.firstChild.append(clipTop);

    const legend = h("div", { class: "kl-legend" },
      h("span", { class: "kl-lg-p" }, h("i"), "P：p(x)"),
      h("span", { class: "kl-lg-q" }, h("i"), "Q：q(x)"),
      h("span", { class: "klb-lg-f" }, h("i"), tr("逐点贡献（净面积 = KL）", "Pointwise term (net area = KL)")),
      h("span", { class: "kl-drag-hint", text: tr("提示：在上图左右拖动可以平移 Q", "Tip: drag horizontally on the top chart to shift Q") })
    );
    const stage = h("div", { class: "kl-stage" }, svg, legend);

    // --- Sliders & readouts ---
    const muVal = h("span", { class: "kl-val" });
    const scVal = h("span", { class: "kl-val" });
    const muInput = h("input", { type: "range", min: String(-MU_MAX), max: String(MU_MAX), step: "0.02" });
    const scInput = h("input", { type: "range", min: String(S_MIN), max: String(S_MAX), step: "0.02" });
    muInput.addEventListener("input", () => { mu = parseFloat(muInput.value); render(); });
    scInput.addEventListener("input", () => { sc = parseFloat(scInput.value); render(); });
    const sliders = h("div", { class: "kl-sliders" },
      h("label", { class: "kl-slider" },
        h("span", { class: "kl-slider-head" }, h("span", { text: tr("Q 的平移", "Shift of Q") }), muVal), muInput),
      h("label", { class: "kl-slider" },
        h("span", { class: "kl-slider-head" }, h("span", { text: tr("Q 的宽度（倍数）", "Width of Q (scale)") }), scVal), scInput)
    );
    const fwdNum = h("strong", { class: "kl-metric-num" });
    const revNum = h("strong", { class: "kl-metric-num" });
    const metrics = h("div", { class: "kl-metrics" },
      h("div", { class: "kl-metric kl-metric--fwd is-active" },
        h("div", { class: "kl-metric-label", text: "KL(P ‖ Q)" }), fwdNum,
        h("div", { class: "kl-metric-sub", text: tr("下图的净面积", "Net area of the lower chart") })),
      h("div", { class: "kl-metric" },
        h("div", { class: "kl-metric-label", text: "KL(Q ‖ P)" }), revNum,
        h("div", { class: "kl-metric-sub", text: tr("反过来算，一般不相等", "Reversed; usually different") }))
    );
    const status = h("div", { class: "kl-status" });
    const foot = h("div", { class: "kl-foot" }, sliders, metrics);
    root.replaceChildren(h("div", { class: "kl" }, topBar, stage, foot, status));

    // --- Drag on the top chart: shift Q, keeping the grab offset ---
    let dragFrom = null;
    const svgX = (clientX) => {
      const rect = svg.getBoundingClientRect();
      return rect.width ? ((clientX - rect.left) / rect.width) * W : 0;
    };
    svg.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      const rect = svg.getBoundingClientRect();
      const y = ((e.clientY - rect.top) / rect.height) * H;
      if (y > TOP_Y0 + TOP_H + GAP / 2) return;
      dragFrom = { x: fromX(svgX(e.clientX)), mu };
      try { svg.setPointerCapture(e.pointerId); } catch (_) { /* synthetic events have no active pointer */ }
    });
    svg.addEventListener("pointermove", (e) => {
      if (!dragFrom) return;
      const next = dragFrom.mu + fromX(svgX(e.clientX)) - dragFrom.x;
      mu = Math.round(Math.max(-MU_MAX, Math.min(MU_MAX, next)) * 50) / 50;
      render();
    });
    const endDrag = () => { dragFrom = null; };
    svg.addEventListener("pointerup", endDrag);
    svg.addEventListener("pointercancel", endDrag);

    function path(xs, ys, toY) {
      let d = "";
      for (let i = 0; i < xs.length; i++) {
        d += (i === 0 ? "M" : "L") + toX(xs[i]).toFixed(1) + "," + toY(ys[i]).toFixed(1);
      }
      return d;
    }

    function render() {
      pSeg.sync();
      qSeg.sync();
      muInput.value = String(mu);
      scInput.value = String(sc);
      muVal.textContent = mu.toFixed(2);
      scVal.textContent = sc.toFixed(2) + "×";

      const pc = SHAPES[pShape].comps;
      const qc = SHAPES[qShape].comps;
      const xs = [], ps = [], qs = [], fs = [];
      let fwd = 0, rev = 0, pMax = 0, qMax = 0, fMax = 0, fMin = 0;
      for (let i = 0; i <= N_GRID; i++) {
        const x = X_MIN + i * DX;
        const lp = logMix(pc, x);
        const lq = logMix(qc, (x - mu) / sc) - Math.log(sc);
        const p = Math.exp(lp), q = Math.exp(lq);
        const f = p * (lp - lq);
        const w = (i === 0 || i === N_GRID ? 0.5 : 1) * DX;
        fwd += w * f;
        rev += w * q * (lq - lp);
        if (i % 2 === 0) { xs.push(x); ps.push(p); qs.push(q); fs.push(f); }
        pMax = Math.max(pMax, p);
        qMax = Math.max(qMax, q);
        fMax = Math.max(fMax, f);
        fMin = Math.min(fMin, f);
      }
      fwd = Math.max(0, fwd);
      rev = Math.max(0, rev);

      // Top panel
      const yMax = Math.max(pMax, Math.min(qMax, 2.2 * pMax)) * 1.12;
      const toYt = (v) => TOP_Y0 + (1 - Math.min(v / yMax, 1.08)) * TOP_H;
      const base = TOP_Y0 + TOP_H;
      const xa = toX(X_MIN).toFixed(1), xb = toX(X_MAX).toFixed(1);
      const pD = path(xs, ps, toYt), qD = path(xs, qs, toYt);
      pLine.setAttribute("d", pD);
      qLine.setAttribute("d", qD);
      pFill.setAttribute("d", `${pD}L${xb},${base}L${xa},${base}Z`);
      qFill.setAttribute("d", `${qD}L${xb},${base}L${xa},${base}Z`);
      topLabels.forEach(({ f, el }) => { el.textContent = (f * yMax).toFixed(2); });

      // Bottom panel: keep 0 visible and leave room for the (small) negative part
      const hi = Math.max(fMax, 0.02) * 1.1;
      const lo = Math.min(fMin * 1.15, -0.12 * hi);
      const toYb = (v) => BOT_Y0 + ((hi - v) / (hi - lo)) * BOT_H;
      const y0 = toYb(0);
      zeroLine.setAttribute("y1", y0);
      zeroLine.setAttribute("y2", y0);
      const fD = path(xs, fs, toYb);
      fLine.setAttribute("d", fD);
      posFill.setAttribute("d", path(xs, fs.map((v) => Math.max(v, 0)), toYb) + `L${xb},${y0}L${xa},${y0}Z`);
      negFill.setAttribute("d", path(xs, fs.map((v) => Math.min(v, 0)), toYb) + `L${xb},${y0}L${xa},${y0}Z`);
      const lab = (el, v, y) => { el.textContent = v.toFixed(2); el.setAttribute("y", y + 4); };
      lab(botTop, hi, BOT_Y0 + 6);
      lab(botZero, 0, y0);
      if (y0 < BOT_Y0 + BOT_H - 24) lab(botLow, lo, BOT_Y0 + BOT_H - 4);
      else botLow.textContent = "";

      fwdNum.textContent = fwd.toFixed(3) + " nats";
      revNum.textContent = rev.toFixed(3) + " nats";
      if (fwd < 5e-4) {
        status.textContent = tr(
          "两条曲线完全重合：p/q 处处为 1，逐点贡献处处为 0，KL = 0。这是 KL 能取到的最小值。",
          "The curves coincide: p/q = 1 everywhere, the pointwise term is 0 everywhere, and KL = 0, its minimum."
        );
      } else {
        const shapeNote = pShape !== qShape
          ? tr("P 和 Q 形状不同，怎么平移、缩放 Q 都到不了 0。", "P and Q have different shapes, so no shift or scale of Q reaches 0. ")
          : "";
        status.textContent = shapeNote + tr(
          "p > q 的地方贡献为正（紫色），q > p 的地方贡献为负（红色），但净面积总是 ≥ 0。两条曲线错开越多，KL 越大；p 有质量而 q 几乎为 0 的地方贡献最大。",
          "Where p > q the term is positive (violet), where q > p it is negative (red), but the net area is always ≥ 0. The more the curves separate, the larger KL; places where p has mass but q ≈ 0 contribute the most."
        );
      }
    }

    render();
  }

  window.NoteViz.define("kl-basic", init);
})();
