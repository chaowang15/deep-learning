/* 旋转的可视化（3d-basics 第 3.1 节和第 4 节）。
   约定和文章、code/geom3d/rotations.py 完全一致：右手系，列向量 x' = R x；
   欧拉角 (yaw ψ, pitch θ, roll φ) 是 Z-Y-X 顺序，R = Rz(ψ) Ry(θ) Rx(φ)（内旋 Z→Y'→X''）；
   四元数 q = (w, x, y, z)，实部在前，Hamilton 乘法。
   两种模式：万向节（三个嵌套的环，pitch 接近 ±90° 时演示万向节锁）和插值（欧拉角线性插值 vs slerp）。
   three.js 只在组件初始化时从 CDN 加载（固定版本）。 */
(function () {
  "use strict";

  // 界面语言跟随页面：英文页是 <html lang="en">
  const EN = (document.documentElement.lang || "").toLowerCase().startsWith("en");
  const tr = (zh, en) => (EN ? en : zh);
  // 在多处用到的文字
  const TXT = {
    play: tr("播放", "Play"),
    pause: tr("暂停", "Pause"),
    euler: tr("欧拉角线性插值", "Euler angles, linear interpolation"),
    slerp: tr("四元数 slerp", "Quaternion slerp")
  };

  const THREE_URL = "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.min.js";
  let threePromise = null;

  function loadThree() {
    if (!threePromise) threePromise = import(THREE_URL);
    return threePromise;
  }

  // ---------- 旋转的数学（和 rotations.py 相同的约定） ----------
  const D2R = Math.PI / 180;

  // q = qz(ψ) ⊗ qy(θ) ⊗ qx(φ)，对应 R = Rz(ψ) Ry(θ) Rx(φ)
  function eulerToQuat(yaw, pitch, roll) {
    const cy = Math.cos(yaw / 2);
    const sy = Math.sin(yaw / 2);
    const cp = Math.cos(pitch / 2);
    const sp = Math.sin(pitch / 2);
    const cr = Math.cos(roll / 2);
    const sr = Math.sin(roll / 2);
    return [
      cr * cp * cy + sr * sp * sy,
      sr * cp * cy - cr * sp * sy,
      cr * sp * cy + sr * cp * sy,
      cr * cp * sy - sr * sp * cy
    ];
  }

  // 文章式 (10)
  function quatToMatrix(q) {
    const [w, x, y, z] = q;
    return [
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    ];
  }

  function dot4(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  }

  function normalize4(q) {
    const n = Math.hypot(q[0], q[1], q[2], q[3]);
    return q.map((v) => v / n);
  }

  // 文章式 (12)：q0·q1 < 0 时先把 q1 取反，走短的那条弧；两者几乎相同时退化为 nlerp
  function slerp(q0, q1, t) {
    let d = dot4(q0, q1);
    let b = q1;
    if (d < 0) {
      d = -d;
      b = q1.map((v) => -v);
    }
    d = Math.min(1, d);
    const om = Math.acos(d);
    const so = Math.sin(om);
    if (so < 1e-6) return normalize4(q0.map((v, i) => (1 - t) * v + t * b[i]));
    const ka = Math.sin((1 - t) * om) / so;
    const kb = Math.sin(t * om) / so;
    return normalize4(q0.map((v, i) => ka * v + kb * b[i]));
  }

  // 两个旋转之间的夹角（弧度），考虑 q 和 −q 是同一个旋转
  function quatAngle(q0, q1) {
    return 2 * Math.acos(Math.min(1, Math.abs(dot4(q0, q1))));
  }

  function rotate(q, v) {
    const R = quatToMatrix(q);
    return R.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
  }

  function fmt(x, d) {
    const s = x.toFixed(d === undefined ? 3 : d);
    return (/^-0\.?0*$/.test(s) ? s.slice(1) : s).replace("-", "−");
  }

  function deg(x) {
    return `${Math.round(x)}°`;
  }

  // ---------- 预设的两个姿态（度） ----------
  const PRESETS = {
    general: { label: tr("一般情况", "General"), a: [0, 0, 0], b: [110, 55, 120] },
    wrap: { label: tr("跨过 ±180°", "Across ±180°"), a: [160, 20, 0], b: [-160, 20, 0] },
    single: { label: tr("只转 roll", "Roll only"), a: [0, 0, 0], b: [0, 0, 150] }
  };

  const COLORS = { yaw: 0x3b82f6, pitch: 0x22a861, roll: 0xef4444, nose: 0xf97316, top: 0x6366f1 };

  // ---------- 组件 ----------
  function init(root) {
    const startMode = root.dataset.mode === "slerp" ? "slerp" : "gimbal";
    root.classList.add("rv");
    root.innerHTML = `<p class="viz-fallback">${tr("正在加载 three.js…", "Loading three.js…")}</p>`;
    return loadThree().then((THREE) => build(root, THREE, startMode));
  }

  function build(root, THREE, startMode) {
    const state = {
      mode: startMode,
      e: [30, 20, 0],
      preset: "general",
      a: PRESETS.general.a.slice(),
      b: PRESETS.general.b.slice(),
      t: 0,
      playing: false
    };

    root.innerHTML = `
      <div class="rv-top">
        <div class="viz-seg" role="tablist" aria-label="${tr("模式", "Mode")}">
          <button type="button" role="tab" data-tab="gimbal">${tr("万向节与欧拉角", '<span class="rv-long">Gimbal &amp; Euler angles</span><span class="rv-short">Gimbal lock</span>')}</button>
          <button type="button" role="tab" data-tab="slerp">${tr("插值：欧拉角 vs slerp", '<span class="rv-long">Interpolation: Euler vs slerp</span><span class="rv-short">Euler vs slerp</span>')}</button>
        </div>
        <div class="rv-actions" data-for="gimbal">
          <button type="button" class="viz-btn viz-btn--primary" data-act="lock">${tr("演示万向节锁", "Show gimbal lock")}</button>
          <button type="button" class="viz-btn" data-act="random">${tr("随机", "Random")}</button>
          <button type="button" class="viz-btn viz-btn--ghost" data-act="zero">${tr("归零", "Reset")}</button>
        </div>
        <div class="rv-actions" data-for="slerp">
          ${Object.entries(PRESETS).map(([k, p]) => `<button type="button" class="viz-btn" data-preset="${k}">${p.label}</button>`).join("")}
          <button type="button" class="viz-btn" data-preset="random">${tr("随机", "Random")}</button>
        </div>
      </div>
      <div class="rv-stage">
        <canvas class="rv-canvas" aria-label="${tr("可以拖动旋转视角的三维视图", "3D view; drag to rotate the camera")}"></canvas>
        <div class="rv-labels" aria-hidden="true"></div>
        <div class="rv-banner" hidden></div>
        <div class="rv-drag-hint">${tr("拖动旋转视角", "Drag to rotate the view")}</div>
      </div>
      <div class="rv-panel" data-for="gimbal">
        <div class="rv-sliders">
          <label class="rv-s rv-yaw"><span class="rv-sname"><i></i>yaw ψ<small>${tr("外环 · 绕 z", "outer ring · about z")}</small></span><input type="range" min="-180" max="180" step="1" data-e="0"><output></output></label>
          <label class="rv-s rv-pitch"><span class="rv-sname"><i></i>pitch θ<small>${tr("中环 · 绕 y′", "middle ring · about y′")}</small></span><input type="range" min="-90" max="90" step="1" data-e="1"><output></output></label>
          <label class="rv-s rv-roll"><span class="rv-sname"><i></i>roll φ<small>${tr("内环 · 绕 x″", "inner ring · about x″")}</small></span><input type="range" min="-180" max="180" step="1" data-e="2"><output></output></label>
        </div>
        <div class="rv-readout">
          <div class="rv-mat"><div class="rv-rlabel">R = R<sub>z</sub>(ψ) R<sub>y</sub>(θ) R<sub>x</sub>(φ)</div><div class="rv-matrix"></div></div>
          <div class="rv-quat"><div class="rv-rlabel">q = (w, x, y, z)</div><div class="rv-qval"></div><div class="rv-rlabel rv-diff"></div></div>
        </div>
      </div>
      <div class="rv-panel" data-for="slerp">
        <div class="rv-play">
          <button type="button" class="viz-btn viz-btn--primary" data-act="play">${TXT.play}</button>
          <label class="rv-t">t <input type="range" min="0" max="1" step="0.005" data-k="t"><output></output></label>
          <div class="rv-poses"></div>
        </div>
        <div class="rv-compare">
          <div class="rv-col rv-col--euler"><div class="rv-col-head">${TXT.euler}</div><div class="rv-col-val" data-v="euler"></div></div>
          <div class="rv-col rv-col--slerp"><div class="rv-col-head">${TXT.slerp}</div><div class="rv-col-val" data-v="slerp"></div></div>
        </div>
        <svg class="rv-chart" viewBox="0 0 600 170" role="img" aria-label="${tr("相对起点转过的角度随 t 的变化", "Angle rotated from the start as a function of t")}"></svg>
        <div class="rv-legend"><span class="rv-lg-nose"><i></i>${tr("机头（x 轴）端点的轨迹", "Path of the nose (x-axis) tip")}</span><span class="rv-lg-top"><i></i>${tr("机顶（z 轴）端点的轨迹", "Path of the top (z-axis) tip")}</span><span class="rv-lg-ghost"><i></i>${tr("半透明：起点 A 和终点 B", "Translucent: start A and end B")}</span></div>
      </div>`;

    const canvas = root.querySelector(".rv-canvas");
    const stage = root.querySelector(".rv-stage");
    const labels = root.querySelector(".rv-labels");
    const banner = root.querySelector(".rv-banner");
    const chart = root.querySelector(".rv-chart");

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    } catch (e) {
      root.innerHTML = `<p class="viz-fallback">${tr("这个浏览器不支持 WebGL，无法显示三维视图。", "This browser does not support WebGL, so the 3D view cannot be shown.")}</p>`;
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x000000, 0);

    const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 100);
    camera.up.set(0, 0, 1); // 世界坐标 z 轴朝上，和文章的 yaw 绕 z 一致
    const orbit = { az: 52 * D2R, el: 18 * D2R, r: 8.2 };

    function placeCamera(r) {
      camera.position.set(
        r * Math.cos(orbit.el) * Math.cos(orbit.az),
        r * Math.cos(orbit.el) * Math.sin(orbit.az),
        r * Math.sin(orbit.el)
      );
      camera.lookAt(0, 0, 0);
    }

    // ---------- 公共的小部件 ----------
    function themeColor(name, fallback) {
      const v = getComputedStyle(root).getPropertyValue(name).trim();
      try {
        return new THREE.Color(v || fallback);
      } catch (e) {
        return new THREE.Color(fallback);
      }
    }

    function lights(scene) {
      scene.add(new THREE.HemisphereLight(0xffffff, 0x8a94a6, 1.6));
      const d = new THREE.DirectionalLight(0xffffff, 1.8);
      d.position.set(4, 3, 6);
      scene.add(d);
    }

    function line(points, color, opts) {
      const g = new THREE.BufferGeometry().setFromPoints(points.map((p) => new THREE.Vector3(p[0], p[1], p[2])));
      const m = opts && opts.dashed
        ? new THREE.LineDashedMaterial({ color, dashSize: 0.08, gapSize: 0.06, transparent: true, opacity: opts.opacity || 1 })
        : new THREE.LineBasicMaterial({ color, transparent: true, opacity: (opts && opts.opacity) || 1 });
      const l = new THREE.Line(g, m);
      if (opts && opts.dashed) l.computeLineDistances();
      return l;
    }

    // 世界坐标轴：x 红、y 绿、z 蓝（细线 + 箭头）
    function worldAxes(len) {
      const g = new THREE.Group();
      [[1, 0, 0, 0xe5484d], [0, 1, 0, 0x30a46c], [0, 0, 1, 0x3e63dd]].forEach(([x, y, z, c]) => {
        const dir = new THREE.Vector3(x, y, z);
        g.add(new THREE.ArrowHelper(dir, new THREE.Vector3(0, 0, 0), len, c, 0.14, 0.07));
      });
      return g;
    }

    // 一架小飞机：机头朝 +x，左翼朝 +y，机顶朝 +z
    function makePlane(scale, ghost, tint) {
      const g = new THREE.Group();
      const mat = (color) =>
        new THREE.MeshStandardMaterial({
          color,
          roughness: 0.55,
          metalness: 0.05,
          transparent: !!ghost,
          opacity: ghost ? 0.22 : 1,
          depthWrite: !ghost
        });
      const body = mat(tint || 0xf1f3f5);
      const wing = mat(ghost ? tint || 0x9aa5b1 : 0x5b7fb8);
      const accent = mat(ghost ? tint || 0x9aa5b1 : 0xf97316);
      const fus = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.08, 1.3, 20), body);
      fus.rotation.z = -Math.PI / 2;
      g.add(fus);
      const nose = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.32, 20), accent);
      nose.rotation.z = -Math.PI / 2;
      nose.position.x = 0.81;
      g.add(nose);
      const w = new THREE.Mesh(new THREE.BoxGeometry(0.34, 1.6, 0.035), wing);
      w.position.set(0.1, 0, 0);
      g.add(w);
      const stab = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.62, 0.03), wing);
      stab.position.set(-0.55, 0, 0.02);
      g.add(stab);
      const fin = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.03, 0.32), accent);
      fin.position.set(-0.56, 0, 0.18);
      g.add(fin);
      g.scale.setScalar(scale);
      return g;
    }

    function ring(radius, color, plane) {
      const mesh = new THREE.Mesh(
        new THREE.TorusGeometry(radius, 0.035, 14, 120),
        new THREE.MeshStandardMaterial({ color, roughness: 0.4, metalness: 0.15 })
      );
      // TorusGeometry 默认在 x-y 平面内
      if (plane === "yz") mesh.rotation.y = Math.PI / 2;
      if (plane === "xz") mesh.rotation.x = Math.PI / 2;
      return mesh;
    }

    function pins(axis, radius, color) {
      const g = new THREE.Group();
      const m = new THREE.MeshStandardMaterial({ color, roughness: 0.35 });
      [-1, 1].forEach((s) => {
        const p = new THREE.Mesh(new THREE.SphereGeometry(0.075, 16, 12), m);
        p.position.set(axis[0] * s * radius, axis[1] * s * radius, axis[2] * s * radius);
        g.add(p);
      });
      // 转轴：穿过两个轴销的虚线
      const L = radius + 0.35;
      g.add(line([[-axis[0] * L, -axis[1] * L, -axis[2] * L], [axis[0] * L, axis[1] * L, axis[2] * L]], color, { dashed: true, opacity: 0.9 }));
      return g;
    }

    // ---------- 万向节场景 ----------
    // outer 绕世界 z 转 ψ，middle 挂在 outer 上绕它的 y 转 θ，inner 挂在 middle 上绕它的 x 转 φ，
    // 飞机固定在 inner 上：飞机的姿态正好是 Rz(ψ) Ry(θ) Rx(φ)。
    const RO = 1.75;
    const RM = 1.47;
    const RI = 1.2;
    const G = { scene: new THREE.Scene() };
    lights(G.scene);
    G.grid = new THREE.GridHelper(4.4, 11);
    G.grid.rotation.x = Math.PI / 2;
    G.grid.position.z = -RO - 0.55;
    G.scene.add(G.grid);
    G.axes = worldAxes(2.5);
    G.axes.position.z = 0;
    G.scene.add(G.axes);
    // 底座：竖直的支架托住外环
    G.stand = new THREE.Group();
    const standMat = new THREE.MeshStandardMaterial({ color: 0x8b95a5, roughness: 0.6 });
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 0.55, 12), standMat);
    post.rotation.x = Math.PI / 2;
    post.position.z = -RO - 0.275;
    G.stand.add(post);
    const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.48, 0.06, 32), standMat);
    foot.rotation.x = Math.PI / 2;
    foot.position.z = -RO - 0.55;
    G.stand.add(foot);
    G.scene.add(G.stand);
    G.outer = new THREE.Group();
    G.outer.add(ring(RO, COLORS.yaw, "yz"), pins([0, 0, 1], RO, COLORS.yaw));
    G.middle = new THREE.Group();
    G.middle.add(ring(RM, COLORS.pitch, "xy"), pins([0, 1, 0], RM, COLORS.pitch));
    G.inner = new THREE.Group();
    G.inner.add(ring(RI, COLORS.roll, "xz"), pins([1, 0, 0], RI, COLORS.roll));
    G.plane = makePlane(0.8, false);
    G.inner.add(G.plane);
    G.middle.add(G.inner);
    G.outer.add(G.middle);
    G.scene.add(G.outer);

    function updateGimbal() {
      const [y, p, r] = state.e.map((v) => v * D2R);
      G.outer.rotation.set(0, 0, y);
      G.middle.rotation.set(0, p, 0);
      G.inner.rotation.set(r, 0, 0);
    }

    // ---------- 插值场景：左边欧拉角线性插值，右边 slerp ----------
    const N = 160;

    function makeInterpScene() {
      const S = { scene: new THREE.Scene() };
      lights(S.scene);
      // 单位球：很淡的球面，加上赤道、两条经线和 ±45° 的纬线
      S.sphere = new THREE.Mesh(
        new THREE.SphereGeometry(1, 48, 32),
        new THREE.MeshBasicMaterial({ color: 0x888888, transparent: true, opacity: 0.06, depthWrite: false })
      );
      S.scene.add(S.sphere);
      S.circles = new THREE.Group();
      const circle = (fn) => {
        const pts = [];
        for (let i = 0; i <= 96; i++) pts.push(fn((i / 96) * Math.PI * 2));
        return line(pts, 0x888888, { opacity: 0.35 });
      };
      S.circles.add(circle((a) => [Math.cos(a), Math.sin(a), 0]));
      S.circles.add(circle((a) => [Math.cos(a), 0, Math.sin(a)]));
      S.circles.add(circle((a) => [0, Math.cos(a), Math.sin(a)]));
      [-1, 1].forEach((k) => {
        const z = k * Math.SQRT1_2;
        S.circles.add(circle((a) => [Math.SQRT1_2 * Math.cos(a), Math.SQRT1_2 * Math.sin(a), z]));
      });
      S.scene.add(S.circles);
      S.axes = worldAxes(1.35);
      S.scene.add(S.axes);
      S.ghostA = makePlane(0.5, true, 0x8796ab);
      S.ghostB = makePlane(0.5, true, 0x8796ab);
      S.scene.add(S.ghostA, S.ghostB);
      S.plane = makePlane(0.5, false);
      S.scene.add(S.plane);
      // 机头方向的箭头一直伸到单位球面，端点在球面上画出轨迹
      S.noseArrow = line([[0, 0, 0], [1, 0, 0]], COLORS.nose, { opacity: 0.9 });
      S.plane.add(S.noseArrow);
      S.noseArrow.scale.setScalar(1 / 0.5);
      const mk = (color) => {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * 3), 3));
        return g;
      };
      S.pathNoseAll = new THREE.Line(mk(), new THREE.LineBasicMaterial({ color: COLORS.nose, transparent: true, opacity: 0.3 }));
      S.pathNose = new THREE.Line(mk(), new THREE.LineBasicMaterial({ color: COLORS.nose }));
      S.pathTopAll = new THREE.Line(mk(), new THREE.LineBasicMaterial({ color: COLORS.top, transparent: true, opacity: 0.25 }));
      S.pathTop = new THREE.Line(mk(), new THREE.LineBasicMaterial({ color: COLORS.top }));
      S.scene.add(S.pathNoseAll, S.pathNose, S.pathTopAll, S.pathTop);
      S.dot = new THREE.Mesh(new THREE.SphereGeometry(0.045, 16, 12), new THREE.MeshBasicMaterial({ color: COLORS.nose }));
      S.dotTop = new THREE.Mesh(new THREE.SphereGeometry(0.035, 16, 12), new THREE.MeshBasicMaterial({ color: COLORS.top }));
      S.scene.add(S.dot, S.dotTop);
      return S;
    }

    const EL = makeInterpScene();
    const SL = makeInterpScene();
    let curve = null;

    // 两种插值在 t ∈ [0, 1] 上的四元数序列
    function computeCurve() {
      const qa = eulerToQuat(...state.a.map((v) => v * D2R));
      const qb = eulerToQuat(...state.b.map((v) => v * D2R));
      const euler = [];
      const sl = [];
      for (let i = 0; i < N; i++) {
        const t = i / (N - 1);
        const e = state.a.map((v, k) => v + t * (state.b[k] - v));
        euler.push(eulerToQuat(...e.map((v) => v * D2R)));
        sl.push(slerp(qa, qb, t));
      }
      const len = (qs) => qs.reduce((s, q, i) => (i ? s + quatAngle(qs[i - 1], q) : 0), 0) / D2R;
      curve = { qa, qb, euler, slerp: sl, lenE: len(euler), lenS: len(sl), direct: quatAngle(qa, qb) / D2R };
      [[EL, euler], [SL, sl]].forEach(([S, qs]) => {
        const pn = S.pathNoseAll.geometry.attributes.position;
        const pt = S.pathTopAll.geometry.attributes.position;
        qs.forEach((q, i) => {
          const a = rotate(q, [1, 0, 0]);
          const b = rotate(q, [0, 0, 1]);
          pn.setXYZ(i, a[0], a[1], a[2]);
          pt.setXYZ(i, b[0], b[1], b[2]);
        });
        pn.needsUpdate = true;
        pt.needsUpdate = true;
        S.pathNose.geometry.attributes.position.copy(pn);
        S.pathTop.geometry.attributes.position.copy(pt);
        S.pathNose.geometry.attributes.position.needsUpdate = true;
        S.pathTop.geometry.attributes.position.needsUpdate = true;
        S.ghostA.quaternion.set(curve.qa[1], curve.qa[2], curve.qa[3], curve.qa[0]);
        S.ghostB.quaternion.set(curve.qb[1], curve.qb[2], curve.qb[3], curve.qb[0]);
      });
    }

    function sampleAt(t) {
      const qa = curve.qa;
      const qb = curve.qb;
      const e = state.a.map((v, k) => v + t * (state.b[k] - v));
      return { e, qe: eulerToQuat(...e.map((v) => v * D2R)), qs: slerp(qa, qb, t) };
    }

    function updateInterp() {
      const t = state.t;
      const s = sampleAt(t);
      const k = Math.max(2, Math.round(t * (N - 1)) + 1);
      [[EL, s.qe], [SL, s.qs]].forEach(([S, q]) => {
        S.plane.quaternion.set(q[1], q[2], q[3], q[0]);
        S.pathNose.geometry.setDrawRange(0, k);
        S.pathTop.geometry.setDrawRange(0, k);
        const a = rotate(q, [1, 0, 0]);
        const b = rotate(q, [0, 0, 1]);
        S.dot.position.set(a[0], a[1], a[2]);
        S.dotTop.position.set(b[0], b[1], b[2]);
      });
    }

    // ---------- 主题颜色 ----------
    function applyTheme() {
      const line = themeColor("--viz-line", "#e6e8eb");
      const muted = themeColor("--viz-muted", "#667085");
      G.grid.material.color = line.clone();
      G.grid.material.transparent = true;
      G.grid.material.opacity = 0.55;
      [EL, SL].forEach((S) => {
        S.sphere.material.color = muted.clone();
        S.circles.children.forEach((c) => {
          c.material.color = muted.clone();
        });
      });
      requestRender();
    }

    // ---------- 尺寸和渲染 ----------
    let W = 0;
    let H = 0;

    function viewports() {
      if (state.mode === "gimbal") return [{ x: 0, y: 0, w: W, h: H, scene: G.scene, r: W < 560 ? 9.4 : orbit.r }];
      const side = W >= 560;
      if (side) {
        const w = Math.floor(W / 2);
        return [
          { x: 0, y: 0, w, h: H, scene: EL.scene, S: EL, r: 5.6 },
          { x: w, y: 0, w: W - w, h: H, scene: SL.scene, S: SL, r: 5.6 }
        ];
      }
      const h = Math.floor(H / 2);
      return [
        { x: 0, y: H - h, w: W, h, scene: EL.scene, S: EL, r: 6.1 },
        { x: 0, y: 0, w: W, h: H - h, scene: SL.scene, S: SL, r: 6.1 }
      ];
    }

    function resize() {
      const w = stage.clientWidth;
      const narrow = w < 560;
      const h = state.mode === "gimbal" ? (narrow ? 390 : 420) : narrow ? 560 : 360;
      stage.style.height = `${h}px`;
      if (w === W && h === H) return;
      W = w;
      H = h;
      renderer.setSize(W, H, false);
      if (state.mode === "slerp" && curve) drawChart();
      requestRender();
    }

    let frame = 0;
    function requestRender() {
      if (!frame) frame = requestAnimationFrame(render);
    }

    const tmp = new THREE.Vector3();

    function project(p, vp) {
      tmp.set(p[0], p[1], p[2]).project(camera);
      return [vp.x + ((tmp.x + 1) / 2) * vp.w, H - vp.y - vp.h + ((1 - tmp.y) / 2) * vp.h, tmp.z];
    }

    function renderLabels(vps) {
      let html = "";
      const put = (p, vp, text, cls) => {
        const [x, y, z] = project(p, vp);
        if (z > 1) return;
        html += `<span class="rv-lab ${cls || ""}" style="transform:translate(${x.toFixed(1)}px,${y.toFixed(1)}px)">${text}</span>`;
      };
      vps.forEach((vp) => {
        camera.aspect = vp.w / vp.h;
        placeCamera(vp.r);
        camera.updateProjectionMatrix();
        if (state.mode === "gimbal") {
          put([2.75, 0, 0], vp, "x", "rv-ax rv-ax-x");
          put([0, 2.75, 0], vp, "y", "rv-ax rv-ax-y");
          put([0, 0, 2.75], vp, "z", "rv-ax rv-ax-z");
        } else {
          put([1.52, 0, 0], vp, "x", "rv-ax rv-ax-x");
          put([0, 1.52, 0], vp, "y", "rv-ax rv-ax-y");
          put([0, 0, 1.52], vp, "z", "rv-ax rv-ax-z");
          const a = rotate(curve.qa, [1.12, 0, 0]);
          const b = rotate(curve.qb, [1.12, 0, 0]);
          put(a, vp, "A", "rv-pose");
          put(b, vp, "B", "rv-pose");
        }
      });
      if (state.mode === "slerp") {
        const side = W >= 560;
        html += `<span class="rv-vtitle rv-vtitle--euler" style="left:12px;top:10px">${TXT.euler}</span>`;
        html += `<span class="rv-vtitle rv-vtitle--slerp" style="left:${side ? Math.floor(W / 2) + 12 : 12}px;top:${side ? 10 : Math.floor(H / 2) + 10}px">${TXT.slerp}</span>`;
        if (!side) html += `<span class="rv-vsplit" style="top:${Math.floor(H / 2)}px"></span>`;
        else html += `<span class="rv-vsplit rv-vsplit--v" style="left:${Math.floor(W / 2)}px"></span>`;
      }
      labels.innerHTML = html;
    }

    function render() {
      frame = 0;
      if (!W || !H) return;
      if (state.mode === "gimbal") updateGimbal();
      else updateInterp();
      const vps = viewports();
      renderer.setScissorTest(false);
      renderer.clear();
      renderer.setScissorTest(true);
      vps.forEach((vp) => {
        renderer.setViewport(vp.x, vp.y, vp.w, vp.h);
        renderer.setScissor(vp.x, vp.y, vp.w, vp.h);
        camera.aspect = vp.w / vp.h;
        placeCamera(vp.r);
        camera.updateProjectionMatrix();
        renderer.render(vp.scene, camera);
      });
      renderer.setScissorTest(false);
      renderLabels(vps);
    }

    // ---------- 拖动旋转视角（鼠标：任意方向；触摸：只转水平方向，竖直方向留给页面滚动） ----------
    let drag = null;
    canvas.addEventListener("pointerdown", (event) => {
      drag = { x: event.clientX, y: event.clientY, az: orbit.az, el: orbit.el, touch: event.pointerType === "touch" };
      canvas.setPointerCapture(event.pointerId);
      stage.classList.add("is-dragging");
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!drag) return;
      orbit.az = drag.az - (event.clientX - drag.x) * 0.008;
      if (!drag.touch) {
        orbit.el = Math.max(-1.2, Math.min(1.35, drag.el + (event.clientY - drag.y) * 0.008));
      }
      requestRender();
    });
    const endDrag = () => {
      drag = null;
      stage.classList.remove("is-dragging");
    };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    // ---------- 万向节模式的界面 ----------
    const sliders = Array.from(root.querySelectorAll("[data-e]"));
    const matEl = root.querySelector(".rv-matrix");
    const qEl = root.querySelector(".rv-qval");
    const diffEl = root.querySelector(".rv-diff");

    function syncGimbal() {
      sliders.forEach((s, i) => {
        s.value = String(Math.round(state.e[i]));
        s.nextElementSibling.textContent = deg(state.e[i]);
      });
      const q = eulerToQuat(...state.e.map((v) => v * D2R));
      const R = quatToMatrix(q);
      matEl.innerHTML = R.map((row) => row.map((v) => `<span>${fmt(v)}</span>`).join("")).join("");
      qEl.textContent = `(${q.map((v) => fmt(v)).join(", ")})`;
      const p = Math.abs(state.e[1]);
      if (p >= 89.5) {
        banner.hidden = false;
        banner.className = "rv-banner is-lock";
        const sign = state.e[1] > 0 ? "−" : "+";
        banner.innerHTML = tr(
          `<b>万向节锁：</b>θ = ${deg(state.e[1])}，中环和外环转到了同一个平面，内环的转轴和外环的转轴重合（两条虚线重合）。旋转只取决于 ψ ${sign} φ，拖 ψ 和拖 φ 的效果一样。`,
          `<b>Gimbal lock:</b> θ = ${deg(state.e[1])}. The middle and outer rings are coplanar, and the inner ring's axis lines up with the outer ring's (the dashed lines overlap). Only ψ ${sign} φ matters: dragging ψ or φ has the same effect.`
        );
        if (state.demo) {
          banner.innerHTML += tr(
            `<span class="rv-demo">演示：现在转的是${state.demo === "psi" ? " ψ（外环，蓝）" : " φ（内环，红）"}，飞机都绕同一根竖直轴转。</span>`,
            `<span class="rv-demo">Demo: turning ${state.demo === "psi" ? "ψ (outer ring, blue)" : "φ (inner ring, red)"}; either way the plane spins about the same vertical axis.</span>`
          );
        }
        diffEl.textContent = `ψ ${state.e[1] > 0 ? "−" : "+"} φ = ${deg(state.e[1] > 0 ? state.e[0] - state.e[2] : state.e[0] + state.e[2])}`;
      } else if (p >= 75) {
        banner.hidden = false;
        banner.className = "rv-banner is-near";
        banner.innerHTML = tr(
          `<b>接近万向节锁：</b>|θ| = ${deg(p)}，外环和内环的转轴夹角只剩 ${deg(90 - p)}，yaw 和 roll 越来越像在绕同一根轴转。`,
          `<b>Near gimbal lock:</b> |θ| = ${deg(p)}. The outer and inner ring axes are only ${deg(90 - p)} apart, so yaw and roll act more and more alike.`
        );
        diffEl.textContent = "";
      } else {
        banner.hidden = true;
        diffEl.textContent = "";
      }
      requestRender();
    }

    root.addEventListener("input", (event) => {
      const i = event.target.dataset.e;
      if (i !== undefined) {
        stopAnim();
        state.e[Number(i)] = Number(event.target.value);
        syncGimbal();
      } else if (event.target.dataset.k === "t") {
        stopAnim();
        state.t = Number(event.target.value);
        syncInterp();
      }
    });

    // ---------- 动画：万向节锁演示、插值播放 ----------
    let anim = null;
    function stopAnim() {
      if (anim) cancelAnimationFrame(anim.id);
      anim = null;
      state.playing = false;
      state.demo = null;
      const pb = root.querySelector('[data-act="play"]');
      if (pb) pb.textContent = TXT.play;
      root.querySelector('[data-act="lock"]').classList.remove("is-on");
    }

    function runAnim(duration, step, done) {
      stopAnim();
      const t0 = performance.now();
      anim = { id: 0 };
      const tick = (now) => {
        if (!anim) return;
        if (!visible) {
          anim.id = requestAnimationFrame(tick);
          return;
        }
        const u = Math.min(1, (now - t0) / duration);
        step(u);
        if (u < 1) anim.id = requestAnimationFrame(tick);
        else {
          anim = null;
          if (done) done();
        }
      };
      anim.id = requestAnimationFrame(tick);
    }

    const ease = (u) => 0.5 - 0.5 * Math.cos(Math.PI * u);

    // 先把 pitch 转到 90°，再分别来回拖 ψ 和 φ：飞机绕同一根竖直轴转，只是方向相反
    function lockDemo() {
      const from = state.e.slice();
      const btn = root.querySelector('[data-act="lock"]');
      const phase = (dur, fn, next) => () =>
        runAnim(dur, (u) => {
          fn(ease(u));
          btn.classList.add("is-on");
          syncGimbal();
        }, next);
      const swing = (k, label) => (u) => {
        const base = [0, 90, 0];
        base[k] = Math.sin(u * Math.PI * 2) * 60;
        state.e = base;
        state.demo = label;
      };
      const seq = phase(1100, (u) => {
        state.e = from.map((v, i) => v + u * ([0, 90, 0][i] - v));
      }, phase(2200, swing(0, "psi"), phase(2200, swing(2, "phi"), () => {
        btn.classList.remove("is-on");
        state.demo = null;
        syncGimbal();
      })));
      seq();
    }

    function setMode(mode) {
      stopAnim();
      state.mode = mode;
      root.querySelectorAll("[data-tab]").forEach((b) => {
        const on = b.dataset.tab === mode;
        b.classList.toggle("is-on", on);
        b.setAttribute("aria-selected", String(on));
      });
      root.querySelectorAll("[data-for]").forEach((el) => {
        el.hidden = el.dataset.for !== mode;
      });
      banner.hidden = true;
      W = 0;
      resize();
      if (mode === "gimbal") syncGimbal();
      else syncInterp();
    }

    // ---------- 插值模式的界面 ----------
    const tIn = root.querySelector('[data-k="t"]');

    function poseText(e) {
      return `(${e.map((v) => Math.round(v)).join("°, ")}°)`;
    }

    function drawChart() {
      // 按实际宽度设 viewBox，文字保持 1:1 的大小
      const W2 = Math.max(300, Math.round(chart.clientWidth || 600));
      const H2 = 170;
      const L = 46;
      const R = 14;
      const T = 26;
      const B = 30;
      chart.setAttribute("viewBox", `0 0 ${W2} ${H2}`);
      const angE = curve.euler.map((q) => quatAngle(curve.qa, q) / D2R);
      const angS = curve.slerp.map((q) => quatAngle(curve.qa, q) / D2R);
      const ymax = Math.max(30, Math.ceil(Math.max(...angE, ...angS) / 30) * 30);
      const x = (t) => L + t * (W2 - L - R);
      const y = (a) => T + (1 - a / ymax) * (H2 - T - B);
      let s = "";
      for (let a = 0; a <= ymax; a += ymax > 120 ? 60 : 30) {
        s += `<line class="rv-gridl" x1="${L}" x2="${W2 - R}" y1="${y(a)}" y2="${y(a)}"/><text class="rv-tick" x="${L - 6}" y="${y(a) + 3.5}" text-anchor="end">${a}°</text>`;
      }
      [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
        s += `<text class="rv-tick" x="${x(t)}" y="${H2 - B + 15}" text-anchor="middle">${t}</text>`;
      });
      s += `<text class="rv-axt" x="${W2 - R}" y="${H2 - 4}" text-anchor="end">t</text>`;
      s += `<text class="rv-axt" x="${L}" y="${T - 12}" text-anchor="start">${tr("相对起点 A 转过的角度", "Angle rotated from start A")}</text>`;
      const poly = (arr, cls) => `<polyline class="${cls}" points="${arr.map((a, i) => `${x(i / (N - 1)).toFixed(1)},${y(a).toFixed(1)}`).join(" ")}"/>`;
      s += poly(angE, "rv-line rv-line--euler") + poly(angS, "rv-line rv-line--slerp");
      const k = Math.round(state.t * (N - 1));
      s += `<line class="rv-cursor" x1="${x(state.t)}" x2="${x(state.t)}" y1="${T}" y2="${H2 - B}"/>`;
      s += `<circle class="rv-pt rv-pt--euler" cx="${x(state.t)}" cy="${y(angE[k])}" r="4"/><circle class="rv-pt rv-pt--slerp" cx="${x(state.t)}" cy="${y(angS[k])}" r="4"/>`;
      chart.innerHTML = s;
    }

    function syncInterp() {
      if (!curve) computeCurve();
      tIn.value = String(state.t);
      tIn.nextElementSibling.textContent = state.t.toFixed(2);
      root.querySelectorAll("[data-preset]").forEach((b) => b.classList.toggle("is-on", b.dataset.preset === state.preset));
      root.querySelector(".rv-poses").innerHTML = tr(
        `A = ${poseText(state.a)}　B = ${poseText(state.b)}<span>（ψ, θ, φ）</span>`,
        `A = ${poseText(state.a)}&emsp;B = ${poseText(state.b)} <span>(ψ, θ, φ)</span>`
      );
      const s = sampleAt(state.t);
      const total = tr("总共转过", "Total rotation");
      root.querySelector('[data-v="euler"]').innerHTML =
        `(ψ, θ, φ) = ${poseText(s.e)}<br>${total} <b>${deg(curve.lenE)}</b>`;
      root.querySelector('[data-v="slerp"]').innerHTML =
        `q = (${s.qs.map((v) => fmt(v, 2)).join(", ")})<br>${total} <b>${deg(curve.lenS)}</b>` +
        tr(`（A、B 之间的最小转角 ${deg(curve.direct)}）`, ` (shortest A→B: ${deg(curve.direct)})`);
      drawChart();
      requestRender();
    }

    function setPreset(key) {
      stopAnim();
      state.preset = key;
      if (key === "random") {
        const r = () => Math.round(Math.random() * 360 - 180);
        state.a = [r(), Math.round(Math.random() * 120 - 60), r()];
        state.b = [r(), Math.round(Math.random() * 120 - 60), r()];
      } else {
        state.a = PRESETS[key].a.slice();
        state.b = PRESETS[key].b.slice();
      }
      computeCurve();
      state.t = 0;
      syncInterp();
    }

    function play() {
      if (state.playing) {
        stopAnim();
        return;
      }
      const start = state.t >= 1 ? 0 : state.t;
      const dur = 3200 * (1 - start);
      runAnim(dur, (u) => {
        state.t = start + (1 - start) * u;
        syncInterp();
      }, () => {
        state.playing = false;
        root.querySelector('[data-act="play"]').textContent = TXT.play;
      });
      state.playing = true;
      root.querySelector('[data-act="play"]').textContent = TXT.pause;
    }

    root.addEventListener("click", (event) => {
      const m = event.target.closest("[data-tab]");
      if (m) return setMode(m.dataset.tab);
      const p = event.target.closest("[data-preset]");
      if (p) return setPreset(p.dataset.preset);
      const a = event.target.closest("[data-act]");
      if (!a) return;
      const act = a.dataset.act;
      if (act === "lock") lockDemo();
      else if (act === "zero") {
        stopAnim();
        state.e = [0, 0, 0];
        syncGimbal();
      } else if (act === "random") {
        stopAnim();
        state.e = [Math.round(Math.random() * 360 - 180), Math.round(Math.random() * 160 - 80), Math.round(Math.random() * 360 - 180)];
        syncGimbal();
      } else if (act === "play") play();
    });

    // 不在屏幕上时暂停动画
    let visible = true;
    new IntersectionObserver((entries) => {
      visible = entries[0].isIntersecting;
    }).observe(root);

    new ResizeObserver(() => requestAnimationFrame(resize)).observe(stage);
    new MutationObserver(applyTheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

    computeCurve();
    applyTheme();
    setMode(state.mode);
  }

  window.NoteViz.define("rotation", init);
})();
