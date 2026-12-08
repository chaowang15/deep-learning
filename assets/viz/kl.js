/* 前向 KL 与反向 KL 交互对比（math-foundation 第 7.2.2 节）。
   目标分布 p(x) 为双峰/波浪分布，模型分布 q(x) = N(μ, σ²) 为单高斯。
   支持：切换目标分布预设、拖动滑块或直接在曲线上水平拖动调节 μ / σ、
   以及分别沿前向 KL(p‖q) 与反向 KL(q‖p) 梯度下降观察 mode covering vs mode seeking。 */
(function () {
  "use strict";

  const EN = (document.documentElement.lang || "").toLowerCase().startsWith("en");
  const tr = (zh, en) => (EN ? en : zh);

  const SVG_NS = "http://www.w3.org/2000/svg";
  const X_MIN = -6;
  const X_MAX = 6;
  const N_GRID = 600;
  const DX = (X_MAX - X_MIN) / N_GRID;
  const EPS = 1e-12;

  const PRESETS = [
    {
      id: "sym",
      label: tr("对称双峰", "Symmetric bimodal"),
      short: tr("对称双峰", "Sym. bimodal"),
      fn: (x) => 0.5 * gauss(x, -2.0, 0.72) + 0.5 * gauss(x, 2.0, 0.72)
    },
    {
      id: "asym",
      label: tr("不对称双峰", "Asymmetric bimodal"),
      short: tr("不对称双峰", "Asym. bimodal"),
      fn: (x) => 0.68 * gauss(x, -1.85, 0.62) + 0.32 * gauss(x, 2.15, 0.85)
    },
    {
      id: "wave",
      label: tr("三峰波浪", "Three-peak wave"),
      short: tr("三峰波浪", "3-peak wave"),
      fn: (x) => {
        const env = Math.exp(-0.16 * x * x);
        const c = Math.cos(1.25 * x);
        return env * (0.12 + 0.88 * c * c);
      }
    }
  ];

  function gauss(x, mu, sd) {
    const z = (x - mu) / sd;
    return Math.exp(-0.5 * z * z) / (sd * Math.sqrt(2 * Math.PI));
  }

  function buildGrid(preset) {
    const xs = new Float64Array(N_GRID + 1);
    const ps = new Float64Array(N_GRID + 1);
    let area = 0;
    for (let i = 0; i <= N_GRID; i++) {
      const x = X_MIN + i * DX;
      xs[i] = x;
      const v = Math.max(0, preset.fn(x));
      ps[i] = v;
      area += v * (i === 0 || i === N_GRID ? 0.5 : 1);
    }
    area *= DX;
    let pMax = 0;
    for (let i = 0; i <= N_GRID; i++) {
      ps[i] /= area;
      if (ps[i] > pMax) pMax = ps[i];
    }
    return { xs, ps, pMax };
  }

  function computeKL(grid, mu, sd) {
    const { xs, ps } = grid;
    let fwd = 0;
    let rev = 0;
    for (let i = 0; i <= N_GRID; i++) {
      const w = (i === 0 || i === N_GRID ? 0.5 : 1) * DX;
      const p = ps[i];
      const q = gauss(xs[i], mu, sd);
      if (p > EPS) fwd += w * p * Math.log(p / Math.max(q, EPS));
      if (q > EPS) rev += w * q * Math.log(q / Math.max(p, EPS));
    }
    return { fwd: Math.max(0, fwd), rev: Math.max(0, rev) };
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
    let presetIdx = 0;
    let grid = buildGrid(PRESETS[presetIdx]);
    let mu = 0.0;
    let sd = 1.0;
    let mode = "manual"; // "manual" | "fwd" | "rev"
    let rafId = null;

    // SVG layout coordinates
    const W = 720;
    const H = 280;
    const PAD_L = 44;
    const PAD_R = 18;
    const PAD_T = 22;
    const PAD_B = 34;
    const PW = W - PAD_L - PAD_R;
    const PH = H - PAD_T - PAD_B;

    const toX = (x) => PAD_L + ((x - X_MIN) / (X_MAX - X_MIN)) * PW;
    const fromX = (px) => X_MIN + ((px - PAD_L) / PW) * (X_MAX - X_MIN);

    // --- Toolbar ---
    const seg = h("div", { class: "viz-seg", role: "group", "aria-label": tr("目标分布", "Target distribution") });
    const presetBtns = PRESETS.map((p, idx) =>
      h("button", {
        type: "button",
        class: idx === 0 ? "is-on" : "",
        onClick: () => selectPreset(idx)
      },
      h("span", { class: "kl-long", text: p.label }),
      h("span", { class: "kl-short", text: p.short }))
    );
    presetBtns.forEach((b) => seg.append(b));

    const btnFwd = h("button", {
      type: "button",
      class: "viz-btn",
      text: tr("优化前向 KL", "Optimize Forward KL"),
      onClick: () => startOpt("fwd")
    });
    const btnRev = h("button", {
      type: "button",
      class: "viz-btn",
      text: tr("优化反向 KL", "Optimize Reverse KL"),
      onClick: () => startOpt("rev")
    });
    const btnReset = h("button", {
      type: "button",
      class: "viz-btn viz-btn--ghost",
      text: tr("重置", "Reset"),
      onClick: reset
    });

    const actions = h("div", { class: "kl-actions" }, btnFwd, btnRev, btnReset);
    const topBar = h("div", { class: "kl-top" }, seg, actions);

    // --- SVG chart ---
    const svg = s("svg", {
      class: "kl-svg",
      viewBox: `0 0 ${W} ${H}`,
      role: "img",
      "aria-label": tr("前向 KL 与反向 KL 拟合单高斯曲线对比图", "Interactive comparison of Forward KL and Reverse KL fitting a single Gaussian")
    });

    const gGrid = s("g", { class: "kl-grid" });
    const gCurves = s("g");
    const gAxis = s("g", { class: "kl-axis" });

    // Static x-axis ticks
    for (let x = -5; x <= 5; x += 1) {
      const px = toX(x);
      if (x % 2 === 0 || x === 0) {
        gGrid.append(s("line", { x1: px, y1: PAD_T, x2: px, y2: H - PAD_B, class: x === 0 ? "kl-grid-zero" : "" }));
        const label = s("text", { x: px, y: H - PAD_B + 17, "text-anchor": "middle" });
        label.textContent = String(x);
        gAxis.append(label);
      }
    }
    // Horizontal baseline & midlines
    const yLines = [0, 0.25, 0.5, 0.75, 1].map((f) => {
      const y = PAD_T + (1 - f) * PH;
      const line = s("line", { x1: PAD_L, y1: y, x2: W - PAD_R, y2: y, class: f === 0 ? "kl-axis-base" : "" });
      gGrid.append(line);
      return line;
    });
    const yLabels = [0, 0.5, 1].map((f) => {
      const y = PAD_T + (1 - f) * PH + 4;
      const t = s("text", { x: PAD_L - 8, y, "text-anchor": "end" });
      gAxis.append(t);
      return { f, el: t };
    });

    const pFill = s("path", { class: "kl-p-fill" });
    const pLine = s("path", { class: "kl-p-line" });
    const qFill = s("path", { class: "kl-q-fill" });
    const qLine = s("path", { class: "kl-q-line" });
    const muLine = s("line", { class: "kl-mu-line", y1: PAD_T, y2: H - PAD_B });
    const muDot = s("circle", { class: "kl-mu-dot", r: 5.5 });

    gCurves.append(pFill, qFill, pLine, qLine, muLine, muDot);
    svg.append(gGrid, gCurves, gAxis);

    const legend = h("div", { class: "kl-legend" },
      h("span", { class: "kl-lg-p" }, h("i"), tr("目标分布 p(x)", "Target p(x)")),
      h("span", { class: "kl-lg-q" }, h("i"), tr("模型分布 q(x) = N(μ, σ²)", "Model q(x) = N(μ, σ²)")),
      h("span", { class: "kl-drag-hint", text: tr("提示：可在图上左右拖动 μ", "Tip: drag horizontally on the chart to move μ") })
    );

    const stage = h("div", { class: "kl-stage" }, svg, legend);

    // --- Controls & readouts ---
    const muVal = h("span", { class: "kl-val" });
    const sdVal = h("span", { class: "kl-val" });
    const muInput = h("input", { type: "range", min: "-3.5", max: "3.5", step: "0.02", value: String(mu) });
    const sdInput = h("input", { type: "range", min: "0.30", max: "2.60", step: "0.02", value: String(sd) });

    muInput.addEventListener("input", () => {
      stopOpt();
      mode = "manual";
      mu = parseFloat(muInput.value);
      render();
    });
    sdInput.addEventListener("input", () => {
      stopOpt();
      mode = "manual";
      sd = parseFloat(sdInput.value);
      render();
    });

    const sliders = h("div", { class: "kl-sliders" },
      h("label", { class: "kl-slider" },
        h("span", { class: "kl-slider-head" }, h("span", { text: tr("均值 μ", "Mean μ") }), muVal),
        muInput
      ),
      h("label", { class: "kl-slider" },
        h("span", { class: "kl-slider-head" }, h("span", { text: tr("标准差 σ", "Std dev σ") }), sdVal),
        sdInput
      )
    );

    const fwdNum = h("strong", { class: "kl-metric-num" });
    const revNum = h("strong", { class: "kl-metric-num" });
    const fwdCard = h("div", { class: "kl-metric kl-metric--fwd" },
      h("div", { class: "kl-metric-label", text: tr("前向 KL(p ‖ q)", "Forward KL(p ‖ q)") }),
      fwdNum,
      h("div", { class: "kl-metric-sub", text: tr("覆盖所有峰 (mode covering)", "Mode covering") })
    );
    const revCard = h("div", { class: "kl-metric kl-metric--rev" },
      h("div", { class: "kl-metric-label", text: tr("反向 KL(q ‖ p)", "Reverse KL(q ‖ p)") }),
      revNum,
      h("div", { class: "kl-metric-sub", text: tr("锁住单峰 (mode seeking)", "Mode seeking") })
    );
    const metrics = h("div", { class: "kl-metrics" }, fwdCard, revCard);
    const status = h("div", { class: "kl-status" });

    const foot = h("div", { class: "kl-foot" }, sliders, metrics);
    const wrap = h("div", { class: "kl" }, topBar, stage, foot, status);

    root.replaceChildren(wrap);

    // --- Pointer drag on SVG to move μ ---
    let dragging = false;
    function setMuFromClientX(clientX) {
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const svgX = ((clientX - rect.left) / rect.width) * W;
      const nextMu = Math.max(-3.5, Math.min(3.5, fromX(svgX)));
      mu = Math.round(nextMu * 50) / 50;
      muInput.value = String(mu);
      render();
    }

    svg.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      dragging = true;
      stopOpt();
      mode = "manual";
      svg.setPointerCapture(e.pointerId);
      setMuFromClientX(e.clientX);
    });
    svg.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      setMuFromClientX(e.clientX);
    });
    svg.addEventListener("pointerup", () => { dragging = false; });
    svg.addEventListener("pointercancel", () => { dragging = false; });

    function stopOpt() {
      if (rafId != null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      btnFwd.classList.remove("viz-btn--primary");
      btnRev.classList.remove("viz-btn--primary");
    }

    function selectPreset(idx) {
      stopOpt();
      presetIdx = idx;
      grid = buildGrid(PRESETS[presetIdx]);
      presetBtns.forEach((b, i) => b.classList.toggle("is-on", i === idx));
      mode = "manual";
      render();
    }

    function reset() {
      stopOpt();
      mu = 0.0;
      sd = 1.0;
      mode = "manual";
      muInput.value = String(mu);
      sdInput.value = String(sd);
      render();
    }

    function startOpt(dir) {
      stopOpt();
      mode = dir;
      (dir === "fwd" ? btnFwd : btnRev).classList.add("viz-btn--primary");

      // Avoid sitting exactly on the symmetry saddle point when minimizing reverse KL
      if (dir === "rev" && Math.abs(mu) < 0.05) {
        mu = presetIdx === 1 ? -0.15 : 0.12;
      }

      let steps = 0;
      const maxSteps = 220;
      const dMu = 1e-3;
      const dSd = 1e-3;

      function tick() {
        const cur = computeKL(grid, mu, sd);
        const val = dir === "fwd" ? cur.fwd : cur.rev;
        const gMu = ((dir === "fwd" ? computeKL(grid, mu + dMu, sd).fwd : computeKL(grid, mu + dMu, sd).rev) - val) / dMu;
        const gSd = ((dir === "fwd" ? computeKL(grid, mu, sd + dSd).fwd : computeKL(grid, mu, sd + dSd).rev) - val) / dSd;

        // Clip gradients for smooth animation across sharp valleys
        const lr = dir === "fwd" ? 0.09 : 0.055;
        const stepMu = Math.max(-0.12, Math.min(0.12, -lr * gMu));
        const stepSd = Math.max(-0.08, Math.min(0.08, -lr * gSd));

        mu = Math.max(-3.5, Math.min(3.5, mu + stepMu));
        sd = Math.max(0.30, Math.min(2.60, sd + stepSd));
        muInput.value = mu.toFixed(2);
        sdInput.value = sd.toFixed(2);
        render();

        steps++;
        if (steps < maxSteps && (Math.abs(stepMu) > 1e-4 || Math.abs(stepSd) > 1e-4)) {
          rafId = requestAnimationFrame(tick);
        } else {
          rafId = null;
        }
      }

      rafId = requestAnimationFrame(tick);
    }

    function buildPaths(yMax) {
      const { xs, ps } = grid;
      const toY = (v) => PAD_T + (1 - Math.min(v / yMax, 1.05)) * PH;
      const base = H - PAD_B;
      // Subsample every 2nd grid point (301 points) for compact SVG path strings
      let pD = "";
      let qD = "";
      for (let i = 0; i <= N_GRID; i += 2) {
        const x = toX(xs[i]).toFixed(1);
        const py = toY(ps[i]).toFixed(1);
        const qy = toY(gauss(xs[i], mu, sd)).toFixed(1);
        pD += (i === 0 ? "M" : "L") + x + "," + py;
        qD += (i === 0 ? "M" : "L") + x + "," + qy;
      }
      const xStart = toX(X_MIN).toFixed(1);
      const xEnd = toX(X_MAX).toFixed(1);
      pLine.setAttribute("d", pD);
      pFill.setAttribute("d", `${pD}L${xEnd},${base}L${xStart},${base}Z`);
      qLine.setAttribute("d", qD);
      qFill.setAttribute("d", `${qD}L${xEnd},${base}L${xStart},${base}Z`);
    }

    function render() {
      const qPeak = gauss(mu, mu, sd);
      const yMax = Math.max(grid.pMax, Math.min(qPeak, 1.35)) * 1.15;

      buildPaths(yMax);

      // Update y-axis tick labels
      yLabels.forEach(({ f, el }) => {
        el.textContent = (f * yMax).toFixed(2);
      });

      // Mean marker
      const mx = toX(mu);
      const my = PAD_T + (1 - Math.min(qPeak / yMax, 1.0)) * PH;
      muLine.setAttribute("x1", mx);
      muLine.setAttribute("x2", mx);
      muDot.setAttribute("cx", mx);
      muDot.setAttribute("cy", my);

      // Readouts
      muVal.textContent = mu.toFixed(2);
      sdVal.textContent = sd.toFixed(2);
      const { fwd, rev } = computeKL(grid, mu, sd);
      fwdNum.textContent = fwd.toFixed(3) + " nats";
      revNum.textContent = rev.toFixed(3) + " nats";

      fwdCard.classList.toggle("is-active", mode === "fwd");
      revCard.classList.toggle("is-active", mode === "rev");

      if (mode === "fwd") {
        status.textContent = tr(
          "前向 KL 最优解：q(x) 把均值拉到整体重心、把标准差拉宽，宁可把概率铺到双峰之间的低谷，也不敢漏掉任何一块 p(x) > 0 的区域。",
          "Forward KL optimum: q(x) centers on the global mean and widens σ to cover all modes, even placing mass in low-density valleys."
        );
      } else if (mode === "rev") {
        status.textContent = tr(
          "反向 KL 最优解：q(x) 收缩 σ 紧紧锁住其中一个高概率峰，避免把质量放到 p(x) ≈ 0 的低谷里，但会直接忽略其余峰。",
          "Reverse KL optimum: q(x) shrinks σ onto a single high-density mode to avoid regions where p(x) ≈ 0, ignoring the other mode(s)."
        );
      } else {
        status.textContent = tr(
          "手动调节中：试着把 μ 移到某个峰顶并缩小 σ，观察前向 KL 飙升而反向 KL 骤降；再点击上方按钮看两个方向的梯度下降收敛结果。",
          "Manual mode: move μ onto one peak and shrink σ to see Forward KL spike while Reverse KL drops, or click a button above to run gradient descent."
        );
      }
    }

    render();
  }

  window.NoteViz.define("kl", init);
})();
