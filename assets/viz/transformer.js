/* Transformer 结构浏览器（transformer-study 第 4.1 节）。
   点选模块查看输入输出 shape、公式、代码和对应小节；带 + 的模块可以展开内部；
   “下一步”按数据流动的顺序走完一次前向：Encoder → Decoder → Generator。
   记号和代码名都以文章为准：B、S、T、d、h、d_h、d_ff、|V|，参考实现 [5] 的类名。 */
(function () {
  "use strict";

  // 界面语言跟随页面的 <html lang>：en 开头用英文，否则中文
  const EN = /^en/i.test(document.documentElement.lang || "");
  const t = (zh, en) => (EN ? en : zh);

  // ---------- 例子：英译中，B = 1 ----------
  const SRC = ["I", "love", "machine", "learning", "!", "<eos>", "<pad>"]; // S = 7，最后一个是 pad
  const TGT = ["<bos>", "我", "爱", "机器", "学习", "！"]; // T = 6，即 tgt[:, :-1]
  const NEXT = ["我", "爱", "机器", "学习", "！", "<eos>"]; // 每个位置要预测的 token，即 tgt[:, 1:]

  function makeDims(d, h) {
    return { B: 1, S: SRC.length, T: TGT.length, d, h, d_h: d / h, d_ff: 4 * d, V: 10000, L: 6 };
  }

  const SYM_HTML = { d_h: "d<sub>h</sub>", d_ff: "d<sub>ff</sub>", V: "|𝒱|" };
  const SYM_SVG = { d_h: [["d", 0], ["h", 1]], d_ff: [["d", 0], ["ff", 1]], V: [["|𝒱|", 0]] };

  function esc(text) {
    return String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  }

  function dimValue(sym, D) {
    return typeof sym === "number" ? sym : D[sym];
  }

  function shapeHtml(shape) {
    return `(${shape.map((s) => (typeof s === "number" ? s : SYM_HTML[s] || s)).join(", ")})`;
  }

  function shapeNum(shape, D) {
    return `(${shape.map((s) => dimValue(s, D)).join(", ")})`;
  }

  // SVG 文字里的下标：用 tspan 的 dy 下移，再移回基线
  function shapeSvg(shape, D, numeric) {
    if (numeric) {
      return esc(shapeNum(shape, D));
    }
    const segs = [["(", 0]];
    shape.forEach((s, i) => {
      if (i) segs.push([", ", 0]);
      if (SYM_SVG[s]) segs.push(...SYM_SVG[s]);
      else segs.push([String(s), 0]);
    });
    segs.push([")", 0]);
    return richSvg(segs);
  }

  function richSvg(segs) {
    let low = 0;
    return segs
      .map(([t, sub]) => {
        const dy = sub === low ? "" : sub ? ' dy="2.5"' : ' dy="-2.5"';
        low = sub;
        return `<tspan${dy}${sub ? ' class="sub"' : ""}>${esc(t)}</tspan>`;
      })
      .join("");
  }

  // 单个记号加上它的数值，例如 “d_ff = 2048”
  function symValueSvg(sym, D) {
    return richSvg([...(SYM_SVG[sym] || [[String(sym), 0]]), [` = ${dimValue(sym, D)}`, 0]]);
  }

  function fmtCount(n) {
    if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
    if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
    return String(n);
  }

  // ---------- 注意力分数的示意数值（固定随机种子） ----------
  function rng(seed) {
    return function () {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const attnCache = {};
  // ctx：enc（Encoder 自注意力）、dec（Decoder 带 mask 的自注意力）、cross（交叉注意力）
  function attnData(ctx) {
    if (attnCache[ctx]) return attnCache[ctx];
    const nq = ctx === "enc" ? SRC.length : TGT.length;
    const nk = ctx === "dec" ? TGT.length : SRC.length;
    const r = rng({ enc: 11, dec: 23, cross: 37 }[ctx]);
    const scores = [];
    const masked = [];
    const probs = [];
    for (let i = 0; i < nq; i++) {
      const row = [];
      const mrow = [];
      for (let j = 0; j < nk; j++) {
        row.push((r() * 2 - 1) * 1.6 + (i === j ? 1.8 : 0));
        mrow.push(ctx === "dec" ? j > i : j === nk - 1);
      }
      const ex = row.map((v, j) => (mrow[j] ? 0 : Math.exp(v)));
      const sum = ex.reduce((a, b) => a + b, 0);
      scores.push(row);
      masked.push(mrow);
      probs.push(ex.map((v) => v / sum));
    }
    attnCache[ctx] = { scores, masked, probs };
    return attnCache[ctx];
  }

  // ---------- 张量小方块 ----------
  // 前面的维度（B、h）画成叠在一起的几层，最后两维画成“行 × 列”：
  // 行是 token，列是特征维（宽度按 log2 缩放）或另一条序列（画成格子）。
  const GRID_KINDS = { ids: 1, scores: 1, masked: 1, attn: 1, mask: 1 };

  function glyph(t, D, small) {
    const u = small ? 3.2 : 6;
    const vals = t.shape.map((s) => dimValue(s, D));
    const n = vals.length;
    const rows = n >= 2 ? vals[n - 2] : 1;
    const cols = vals[n - 1];
    const stack = vals.slice(0, Math.max(0, n - 2)).reduce((a, b) => a * b, 1);
    const grid = !!GRID_KINDS[t.kind];
    // 特征维的宽度按 √维数 缩放，太宽（词表）时截断并画一个折断号
    const cap = small ? 64 : 150;
    const full = Math.round(Math.sqrt(cols) * (small ? 1.25 : 2.4));
    const w = grid ? cols * u : Math.min(cap, full);
    const broken = !grid && full > cap;
    const h = rows * u;
    const layers = Math.min(stack, small ? 3 : 4);
    const off = small ? 3 : 5;
    const W = w + (layers - 1) * off;
    const H = h + (layers - 1) * off;
    const cls = `g-${t.kind}`;
    let s = "";
    for (let k = layers - 1; k >= 1; k--) {
      s += `<rect class="g-back ${cls}" x="${k * off}" y="${(layers - 1 - k) * off}" width="${w}" height="${h}" rx="1.5"/>`;
    }
    const fy = (layers - 1) * off;
    if (grid) {
      const data = t.ctx && t.ctx !== "src" && t.ctx !== "tgt" ? attnData(t.ctx) : null;
      for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
          let c = "g-cell";
          let op = 1;
          if (t.kind === "ids") {
            c = t.ctx === "src" && j === cols - 1 ? "g-cell g-pad" : "g-cell g-id";
          } else if (data) {
            const m = data.masked[i] && data.masked[i][j];
            if (t.kind === "mask") {
              c = m ? "g-cell g-neg" : "g-cell g-ok";
            } else if (t.kind === "attn") {
              op = m ? 0 : Math.min(1, 0.12 + Math.sqrt(data.probs[i][j]) * 1.05);
              c = m ? "g-cell g-zero" : "g-cell g-prob";
            } else if (t.kind === "masked" && m) {
              c = "g-cell g-neg";
            } else {
              const v = data.scores[i][j];
              op = Math.max(0.12, Math.min(0.95, 0.45 + v * 0.2));
              c = "g-cell g-heat";
            }
          }
          s += `<rect class="${c}" x="${j * u}" y="${fy + i * u}" width="${u}" height="${u}"${op < 1 ? ` fill-opacity="${op.toFixed(2)}"` : ""}/>`;
        }
      }
      s += `<rect class="g-frame" x="0" y="${fy}" width="${w}" height="${h}"/>`;
    } else {
      s += `<rect class="g-face ${cls}" x="0" y="${fy}" width="${w}" height="${h}" rx="1.5"/>`;
      for (let i = 1; i < rows; i++) {
        s += `<line class="g-grid" x1="0" x2="${w}" y1="${fy + i * u}" y2="${fy + i * u}"/>`;
      }
      const stripes = Math.min(cols, Math.floor(w / (small ? 4 : 5)));
      for (let j = 1; j < stripes; j++) {
        const x = ((j * w) / stripes).toFixed(1);
        s += `<line class="g-grid g-vgrid" x1="${x}" x2="${x}" y1="${fy}" y2="${fy + h}"/>`;
      }
      if (broken) {
        const bx = w - (small ? 12 : 22);
        s += `<path class="g-break" d="M${bx},${fy - 2}l-3,${h + 4}M${bx + 4},${fy - 2}l-3,${h + 4}"/>`;
      }
    }
    return { svg: s, w: W, h: H, stack };
  }

  function glyphSvg(t, D, small) {
    const g = glyph(t, D, small);
    const pad = 1;
    return `<svg class="tx-glyph" width="${g.w + 2 * pad}" height="${g.h + 2 * pad}" viewBox="${-pad} ${-pad} ${g.w + 2 * pad} ${g.h + 2 * pad}" aria-hidden="true">${g.svg}</svg>`;
  }

  // ---------- 文章小节链接 ----------
  // 链接文字；锚点在运行时按节号找（中英文页的节号相同，标题 id 不同）
  const SEC = {
    "4.1": t("4.1 节 Transformer 流程图", "Section 4.1: The Transformer flow chart"),
    "4.2.1": t("4.2.1 节 输入 Embedding", "Section 4.2.1: Input embedding"),
    "4.2.2": t("4.2.2 节 位置编码", "Section 4.2.2: Positional encoding"),
    "4.4": t("4.4 节 缩放点积注意力", "Section 4.4: Scaled dot-product attention"),
    "4.5": t("4.5 节 多头注意力", "Section 4.5: Multi-head attention"),
    "4.6": t("4.6 节 注意力之后的操作", "Section 4.6: Operations after attention"),
    "4.7.3": t("4.7.3 节 EncoderLayer 和 Encoder", "Section 4.7.3: EncoderLayer and Encoder"),
    "4.8.2": t("4.8.2 节 带 mask 的自注意力", "Section 4.8.2: Masked self-attention"),
    "4.8.3": t("4.8.3 节 交叉注意力", "Section 4.8.3: Cross-attention"),
    "4.8.4": t("4.8.4 节 Decoder 的实现", "Section 4.8.4: The Decoder implementation"),
    "4.9": t("4.9 节 完整的 Transformer", "Section 4.9: The complete Transformer"),
    "4.10.2": t("4.10.2 节 损失", "Section 4.10.2: The loss"),
    "4.11": t("4.11 节 推理", "Section 4.11: Inference")
  };

  const secIds = {};
  // 页面里文字以 “节号 + 空格” 开头的 h2 / h3 / h4 的 id；找不到时返回 null
  function secId(num) {
    if (!(num in secIds)) {
      const prefix = `${num} `;
      const h = Array.from(document.querySelectorAll("h2[id], h3[id], h4[id]")).find((el) => el.textContent.trim().startsWith(prefix));
      secIds[num] = h ? h.id : null;
    }
    return secIds[num];
  }

  const NN_NORM_HREF = t("/deep-learning/nn-basics/#101-四种归一化", "/deep-learning/en/nn-basics/#101-four-kinds-of-normalization");

  // ---------- 每个模块的说明 ----------
  // 返回 { title, en, kind, desc, ins, outs, tex, code, params, sec, expand }
  // ins / outs 里的张量：{ name, shape, kind, ctx }
  function seqOf(ctx) {
    return ctx === "enc" ? "S" : "T";
  }

  function act(name, L, extra) {
    return Object.assign({ name, shape: ["B", L, "d"], kind: "act" }, extra);
  }

  function info(id, ctx, D) {
    const L = seqOf(ctx);
    const Lk = ctx === "dec" ? "T" : "S";
    const side = ctx === "enc" ? "Encoder" : "Decoder";
    const mhaParams = `4d² + 4d = ${fmtCount(4 * D.d * D.d + 4 * D.d)}`;
    const ffnParams = `2·d·d<sub>ff</sub> + d<sub>ff</sub> + d = ${fmtCount(2 * D.d * D.d_ff + D.d_ff + D.d)}`;
    const maskName = ctx === "dec" ? "tgt_mask" : "src_mask";
    const maskShape = ctx === "dec" ? ["B", "T", "T"] : ["B", 1, "S"];
    switch (id) {
      // ----- 整体结构 -----
      case "src_ids":
        return {
          title: t("源句子 token id", "Source token ids"), en: "src", kind: "io",
          desc: t("英文源句子切成 token、查词表得到的整数 id。batch 里的句子补齐到同一长度，不足的位置补 pad（id 为 0）。这里 S = 7，最后一个是 pad。",
            "The English source sentence, split into tokens and looked up in the vocabulary as integer ids. Sentences in a batch are padded to the same length with pad (id 0). Here S = 7, and the last token is a pad."),
          ins: [], outs: [{ name: "src", shape: ["B", "S"], kind: "ids", ctx: "src", tokens: SRC }],
          tex: String.raw`\text{src}\in\{0,1,\dots,|\mathcal V|-1\}^{B\times S}`,
          code: "batch.src", sec: "4.2.1"
        };
      case "tgt_ids":
        return {
          title: t("目标句子 token id（右移一位）", "Target token ids (shifted right)"), en: "tgt[:, :-1]", kind: "io",
          desc: t("Decoder 的输入是目标句子去掉最后一个 token、以 &lt;bos&gt; 开头，每个位置要预测的是下一个 token（teacher forcing）。训练时整句一起送进去，靠 mask 挡住未来的位置。这里 T = 6。",
            "The Decoder input is the target sentence without its last token, starting with &lt;bos&gt;; each position predicts the next token (teacher forcing). During training the whole sentence goes in at once, and the mask hides future positions. Here T = 6."),
          ins: [], outs: [{ name: "tgt", shape: ["B", "T"], kind: "ids", ctx: "tgt", tokens: TGT }],
          tex: t(String.raw`\begin{aligned}\text{输入}&:\ \texttt{tgt[:, :-1]}\\\text{目标}&:\ \texttt{tgt[:, 1:]}\end{aligned}`,
            String.raw`\begin{aligned}\text{input}&:\ \texttt{tgt[:, :-1]}\\\text{target}&:\ \texttt{tgt[:, 1:]}\end{aligned}`),
          code: t("batch.tgt，batch.tgt_y", "batch.tgt, batch.tgt_y"), sec: "4.10.2"
        };
      case "src_emb":
      case "tgt_emb":
        return {
          title: "Embedding ×√d", en: "Embeddings", kind: "embed",
          desc: t(`用一张 |𝒱|×d 的查找表把每个 id 变成 d 维向量，再乘以 √d（= ${Math.sqrt(D.d).toFixed(1)}），让它和位置编码的数值相当。${ctx === "dec" ? "Decoder 用目标语言的词表。" : ""}`,
            `A |𝒱|×d lookup table turns each id into a d-dimensional vector, which is then multiplied by √d (= ${Math.sqrt(D.d).toFixed(1)}) so that its scale is comparable to the positional encoding.${ctx === "dec" ? " The Decoder uses the target-language vocabulary." : ""}`),
          ins: [{ name: ctx === "enc" ? "src" : "tgt", shape: ["B", L], kind: "ids", ctx: ctx === "enc" ? "src" : "tgt", tokens: ctx === "enc" ? SRC : TGT }],
          outs: [act("X", L)],
          tex: String.raw`X=\text{Embed}(\text{ids})\cdot\sqrt{d}`,
          code: t("Embeddings.forward：", "Embeddings.forward: ") + "self.lut(x) * math.sqrt(self.d_model)",
          params: `|𝒱|·d = ${fmtCount(D.V * D.d)}`, sec: "4.2.1"
        };
      case "src_pe":
      case "tgt_pe":
        return {
          title: t("位置编码", "Positional encoding"), en: t("Positional Encoding", "PositionalEncoding"), kind: "embed",
          desc: t("加上只取决于位置的 sin / cos 编码，让模型分得出词序；之后有一个 dropout。结果就是第 1 层的输入。",
            "Adds a sin / cos encoding that depends only on the position, so the model can tell word order; a dropout follows. The result is the input to layer 1."),
          ins: [act("X", L)], outs: [act("X + PE", L)],
          tex: String.raw`\begin{aligned}X&=X+PE_{[:${L}]}\\PE_{(pos,2i)}&=\sin\big(pos/10000^{2i/d}\big)\\PE_{(pos,2i+1)}&=\cos\big(pos/10000^{2i/d}\big)\end{aligned}`,
          code: "PositionalEncoding.forward",
          params: t("0（pe 是 buffer，不训练）", "0 (pe is a buffer, not trained)"), sec: "4.2.2"
        };
      case "enc_layer":
        return {
          title: "EncoderLayer ×L", en: "Encoder", kind: "container",
          desc: t(`L = ${D.L} 个结构相同、参数不共享的层。每层两个子层：多头自注意力和前馈网络，各自后面跟一个 Add & Norm。输入输出形状相同。`,
            `L = ${D.L} layers with the same structure and unshared parameters. Each layer has two sublayers, multi-head self-attention and a feed-forward network, each followed by Add & Norm. Input and output have the same shape.`),
          ins: [act("X", "S"), { name: "src_mask", shape: ["B", 1, "S"], kind: "mask", ctx: "enc" }],
          outs: [act("X", "S")],
          tex: String.raw`\begin{aligned}X&=\text{LayerNorm}(X+\text{MultiHead}(X))\\X&=\text{LayerNorm}(X+\text{FFN}(X))\end{aligned}`,
          code: t("EncoderLayer、Encoder", "EncoderLayer, Encoder"),
          params: t(`每层 ${fmtCount(4 * D.d * D.d + 4 * D.d + 2 * D.d * D.d_ff + D.d_ff + D.d + 4 * D.d)}（注意力 + FFN + 2 个 LayerNorm）`,
            `${fmtCount(4 * D.d * D.d + 4 * D.d + 2 * D.d * D.d_ff + D.d_ff + D.d + 4 * D.d)} per layer (attention + FFN + 2 LayerNorms)`),
          sec: "4.7.3"
        };
      case "dec_layer":
        return {
          title: "DecoderLayer ×L", en: "Decoder", kind: "container",
          desc: t(`同样 L = ${D.L} 层。每层三个子层：带 mask 的自注意力、交叉注意力（K、V 来自 memory）、前馈网络，各自后面跟一个 Add & Norm。`,
            `Also L = ${D.L} layers. Each layer has three sublayers: masked self-attention, cross-attention (K and V come from memory) and a feed-forward network, each followed by Add & Norm.`),
          ins: [act("x", "T"), act("memory", "S"), { name: "src_mask", shape: ["B", 1, "S"], kind: "mask", ctx: "cross" }, { name: "tgt_mask", shape: ["B", "T", "T"], kind: "mask", ctx: "dec" }],
          outs: [act("x", "T")],
          tex: String.raw`\begin{aligned}x&=\text{LayerNorm}(x+\text{MaskedMHA}(x))\\x&=\text{LayerNorm}(x+\text{MHA}(x,\text{mem},\text{mem}))\\x&=\text{LayerNorm}(x+\text{FFN}(x))\end{aligned}`,
          code: t("DecoderLayer、Decoder", "DecoderLayer, Decoder"),
          params: t(`每层 ${fmtCount(2 * (4 * D.d * D.d + 4 * D.d) + 2 * D.d * D.d_ff + D.d_ff + D.d + 6 * D.d)}`,
            `${fmtCount(2 * (4 * D.d * D.d + 4 * D.d) + 2 * D.d * D.d_ff + D.d_ff + D.d + 6 * D.d)} per layer`),
          sec: "4.8.4"
        };
      case "enc_attn":
      case "dec_attn":
        return {
          title: ctx === "enc" ? t("多头自注意力", "Multi-head self-attention") : t("带 mask 的多头自注意力", "Masked multi-head self-attention"),
          en: ctx === "enc" ? "Multi-Head Self-Attention" : "Masked Multi-Head Attention", kind: "attn",
          desc: ctx === "enc"
            ? t("Q、K、V 都来自同一个 X。h 个头并行计算缩放点积注意力，再拼接、投影回 d 维。src_mask 只屏蔽 pad。",
              "Q, K and V all come from the same X. The h heads compute scaled dot-product attention in parallel; the results are concatenated and projected back to d dimensions. src_mask masks only the pads.")
            : t("结构和 Encoder 的自注意力完全相同，区别是 tgt_mask：同时屏蔽 pad 和未来的位置，第 i 个 token 只能看到前 i 个 token。",
              "Exactly the same structure as the Encoder's self-attention; the difference is tgt_mask, which masks both pads and future positions, so token i can only see the first i tokens."),
          ins: [act("X", L), { name: maskName, shape: maskShape, kind: "mask", ctx }],
          outs: [act("MultiHead(X)", L)],
          tex: String.raw`\begin{aligned}\text{MultiHead}(X)&=\text{Concat}(\text{head}_1,\dots,\text{head}_h)\,W^O\\\text{head}_i&=\text{softmax}\Big(\frac{Q_iK_i^\top}{\sqrt{d_h}}+M\Big)V_i\end{aligned}`,
          code: t("MultiHeadedAttention.forward；在层里调用 ", "MultiHeadedAttention.forward; called in the layer as ") + `self_attn(x, x, x, ${ctx === "enc" ? "mask" : "tgt_mask"})`,
          params: mhaParams, sec: ctx === "enc" ? "4.5" : "4.8.2", expand: `attn:${ctx}`
        };
      case "dec_cross":
        return {
          title: t("交叉注意力", "Cross-attention"), en: "Cross-Attention", kind: "attn",
          desc: t("Q 来自 Decoder 上一个子层的输出（长度 T），K、V 来自 Encoder 的输出 memory（长度 S）。计算和自注意力完全相同，只是分数矩阵是 T×S；mask 用 src_mask 屏蔽源句子的 pad。",
            "Q comes from the output of the previous Decoder sublayer (length T), and K and V come from the Encoder output memory (length S). The computation is the same as self-attention, except that the score matrix is T×S; the mask is src_mask, which masks the pads of the source sentence."),
          ins: [act("x → Q", "T"), act("memory → K, V", "S"), { name: "src_mask", shape: ["B", 1, "S"], kind: "mask", ctx: "cross" }],
          outs: [act(t("输出", "Output"), "T")],
          tex: String.raw`\begin{aligned}Q&=xW^Q\\K&=\text{mem}\,W^K,\quad V=\text{mem}\,W^V\\\text{head}_i&=\text{softmax}\Big(\frac{Q_iK_i^\top}{\sqrt{d_h}}+M\Big)V_i\end{aligned}`,
          code: "self.src_attn(x, memory, memory, src_mask)",
          params: mhaParams, sec: "4.8.3", expand: "attn:cross"
        };
      case "enc_an1":
      case "enc_an2":
      case "dec_an1":
      case "dec_an2":
      case "dec_an3":
        return {
          title: "Add & Norm", en: t("残差 + LayerNorm", "residual + LayerNorm"), kind: "norm",
          desc: t("把子层的输入和输出相加（残差连接），再对每个 token 的 d 维向量做 LayerNorm。图里按原论文画成 Post-LN；参考实现是 Pre-LN：x + dropout(sublayer(norm(x)))，展开后可以看到对比。",
            "Adds the sublayer's input to its output (residual connection), then applies LayerNorm to each token's d-dimensional vector. The diagram follows the original paper (Post-LN); the reference implementation is Pre-LN, x + dropout(sublayer(norm(x))). Expand it to compare."),
          ins: [act("X", L), act("Sublayer(X)", L)], outs: [act("LayerNorm(X + Sublayer(X))", L)],
          tex: String.raw`X=\text{LayerNorm}\big(X+\text{Sublayer}(X)\big)`,
          code: "SublayerConnection.forward",
          params: "2d = " + fmtCount(2 * D.d) + t("（LayerNorm 的 γ、β）", " (LayerNorm γ and β)"), sec: "4.6", expand: `addnorm:${ctx}`
        };
      case "enc_ffn":
      case "dec_ffn":
        return {
          title: t("前馈网络 FFN", "Position-wise feed-forward network (FFN)"), en: "Position-wise Feed-Forward", kind: "ffn",
          desc: t("两个 Linear 中间一个 ReLU，中间层升到 d_ff = 4d 维。同一组参数作用在每个位置上，位置之间不交互。",
            "Two Linear layers with a ReLU in between; the middle layer is widened to d_ff = 4d dimensions. The same parameters are applied at every position, and positions do not interact."),
          ins: [act("X", L)], outs: [act("FFN(X)", L)],
          tex: String.raw`\text{FFN}(x)=\max(0,\,xW_1+b_1)\,W_2+b_2`,
          code: t("PositionwiseFeedForward.forward：", "PositionwiseFeedForward.forward: ") + "self.w_2(self.dropout(self.w_1(x).relu()))",
          params: ffnParams, sec: "4.6", expand: `ffn:${ctx}`
        };
      case "enc_norm":
        return {
          title: t("最后的 LayerNorm → memory", "Final LayerNorm → memory"), en: "Encoder.norm", kind: "norm",
          desc: t("参考实现是 Pre-LN，残差相加后的结果没有归一化，所以 L 层之后补一层 LayerNorm。输出叫 memory，Decoder 的每一层交叉注意力都用它来算 K、V。",
            "The reference implementation is Pre-LN, so the sum after each residual connection is not normalized; one more LayerNorm is added after the L layers. Its output is called memory, and the cross-attention in every Decoder layer computes K and V from it."),
          ins: [act("X", "S")], outs: [act("memory", "S")],
          tex: String.raw`\text{memory}=\text{LayerNorm}(X)`,
          code: t("Encoder.forward 末尾的 self.norm(x)", "self.norm(x) at the end of Encoder.forward"), params: "2d = " + fmtCount(2 * D.d), sec: "4.7.3"
        };
      case "dec_norm":
        return {
          title: t("最后的 LayerNorm", "Final LayerNorm"), en: "Decoder.norm", kind: "norm",
          desc: t("和 Encoder 一样，Pre-LN 需要在 L 层之后补一层 LayerNorm。", "As in the Encoder, Pre-LN needs one more LayerNorm after the L layers."),
          ins: [act("x", "T")], outs: [act("x", "T")],
          tex: String.raw`x=\text{LayerNorm}(x)`,
          code: t("Decoder.forward 末尾的 self.norm(x)", "self.norm(x) at the end of Decoder.forward"), params: "2d = " + fmtCount(2 * D.d), sec: "4.8.4"
        };
      case "gen_proj":
        return {
          title: t("Linear：投影到词表", "Linear: project to the vocabulary"), en: "Generator.proj", kind: "gen",
          desc: t("把每个位置的 d 维向量投影成 |𝒱| 个 logits（目标语言词表的大小，这里取 10000）。",
            "Projects the d-dimensional vector at each position to |𝒱| logits (the size of the target vocabulary, 10000 here)."),
          ins: [act("x", "T")], outs: [{ name: "logits", shape: ["B", "T", "V"], kind: "probs" }],
          tex: String.raw`\text{logits}=x\,W_{\text{proj}}+b`,
          code: t("Generator：", "Generator: ") + "self.proj = nn.Linear(d_model, vocab)",
          params: `d·|𝒱| + |𝒱| = ${fmtCount(D.d * D.V + D.V)}`, sec: "4.9"
        };
      case "gen_softmax":
        return {
          title: "log_softmax", en: "Generator", kind: "softmax",
          desc: t("在词表维上做 log_softmax，得到每个位置在整个词表上的 log 概率。训练时它和 label smoothing 后的目标分布算 KL 散度（4.10 节）。",
            "log_softmax over the vocabulary dimension gives each position's log probabilities over the whole vocabulary. During training, the loss is the KL divergence between them and the label-smoothed target distribution (Section 4.10)."),
          ins: [{ name: "logits", shape: ["B", "T", "V"], kind: "probs" }],
          outs: [{ name: t("log 概率", "log probs"), shape: ["B", "T", "V"], kind: "probs" }],
          tex: String.raw`\begin{aligned}&\log p(y_{t+1}\mid y_{\le t},\text{src})\\&\quad=\log\text{softmax}(\text{logits})\end{aligned}`,
          code: "F.log_softmax(self.proj(x), dim=-1)", params: "0", sec: "4.9"
        };
      case "out":
        return {
          title: t("输出：下一个 token 的分布", "Output: next-token distribution"), en: "prediction", kind: "io",
          desc: t(`位置 i 的分布预测第 i + 1 个 token：训练时和 tgt[:, 1:]（${NEXT.join(" ")}）比较算损失，一次前向得到所有位置的损失；推理时只取最后一个位置 out[:, -1]，选出的 token 拼到输入后面再算下一步。`,
            `The distribution at position i predicts token i + 1. During training it is compared with tgt[:, 1:] (<span lang="zh-CN">${NEXT.join(" ")}</span>) to compute the loss, so one forward pass gives the loss at every position; at inference only the last position out[:, -1] is used, and the chosen token is appended to the input for the next step.`),
          ins: [{ name: t("log 概率", "log probs"), shape: ["B", "T", "V"], kind: "probs" }],
          outs: [{ name: t("目标 tgt[:, 1:]", "target tgt[:, 1:]"), shape: ["B", "T"], kind: "ids", ctx: "tgt", tokens: NEXT }],
          tex: t(String.raw`\begin{aligned}\text{训练}&:\ \mathcal L=\textstyle\sum_t \mathrm{KL}\big(y'_t\,\Vert\,p_t\big)\\\text{推理}&:\ \hat y=\arg\max\, p_{\text{last}}\end{aligned}`,
            String.raw`\begin{aligned}\text{training}&:\ \mathcal L=\textstyle\sum_t \mathrm{KL}\big(y'_t\,\Vert\,p_t\big)\\\text{inference}&:\ \hat y=\arg\max\, p_{\text{last}}\end{aligned}`),
          code: t("SimpleLossCompute、evaluate", "SimpleLossCompute, evaluate"), sec: "4.11"
        };

      // ----- 注意力内部（ctx = enc / dec / cross） -----
      case "in_x":
        return ctx === "cross"
          ? { title: t("x：Decoder 一侧", "x: the Decoder side"), en: t("query 的来源", "source of the query"), kind: "io", desc: t("Decoder 上一个子层（带 mask 的自注意力 + Add & Norm）的输出，只用来算 Q。", "The output of the previous Decoder sublayer (masked self-attention + Add & Norm); it is used only to compute Q."), ins: [], outs: [act("x", "T")], tex: String.raw`x\in\mathbb R^{B\times T\times d}`, code: t("src_attn(x, memory, memory, src_mask) 的第一个参数", "first argument of src_attn(x, memory, memory, src_mask)"), sec: "4.8.3" }
          : { title: t("X：子层的输入", "X: input to the sublayer"), en: "query = key = value", kind: "io", desc: t(`自注意力里 Q、K、V 来自同一个张量：${side} 上一层的输出（第 1 层是 embedding 加位置编码）。`, `In self-attention, Q, K and V come from the same tensor: the output of the previous ${side} layer (for layer 1, the embedding plus positional encoding).`), ins: [], outs: [act("X", L)], tex: String.raw`X\in\mathbb R^{B\times ${L}\times d}`, code: `self_attn(x, x, x, ${ctx === "enc" ? "mask" : "tgt_mask"})`, sec: "4.4" };
      case "in_mem":
        return { title: t("memory：Encoder 的输出", "memory: the Encoder output"), en: t("key、value 的来源", "source of the keys and values"), kind: "io", desc: t("Encoder 最后一层 LayerNorm 的输出。每一层 Decoder 的交叉注意力都用同一个 memory，Encoder 只算一次。", "The output of the Encoder's final LayerNorm. The cross-attention in every Decoder layer uses the same memory, so the Encoder runs only once."), ins: [], outs: [act("memory", "S")], tex: String.raw`\text{memory}\in\mathbb R^{B\times S\times d}`, code: "Transformer.encode(src, src_mask)", sec: "4.8.3" };
      case "q_proj":
      case "k_proj":
      case "v_proj": {
        const which = id[0].toUpperCase();
        const len = which === "Q" ? L : Lk;
        const from = ctx === "cross" ? (which === "Q" ? "x" : "memory") : "X";
        const idx = { Q: 0, K: 1, V: 2 }[which];
        return {
          title: t(`Linear：算出 ${which}`, `Linear: compute ${which}`), en: t(`${which.toLowerCase()} 投影`, `${which.toLowerCase()} projection`), kind: "linear",
          desc: t(`一个 d×d 的 Linear。实现里把 h 个头各自的 d×d<sub>h</sub> 投影矩阵并排拼成一个 d×d，一次算出所有头的 ${which}。${ctx === "cross" ? (which === "Q" ? "交叉注意力中 Q 来自 Decoder 一侧。" : "交叉注意力中 K、V 来自 memory，长度是 S。") : ""}`,
            `A d×d Linear. The implementation places the h per-head d×d<sub>h</sub> projection matrices side by side as one d×d matrix, so ${which} for all heads is computed at once.${ctx === "cross" ? (which === "Q" ? " In cross-attention, Q comes from the Decoder side." : " In cross-attention, K and V come from memory, with length S.") : ""}`),
          ins: [act(from, len)], outs: [act(which, len)],
          tex: String.raw`${which}=${from === "memory" ? String.raw`\text{memory}\,` : from}W^{${which}},\qquad W^{${which}}\in\mathbb R^{d\times d}`,
          code: `self.linears[${idx}](${which === "Q" ? "query" : which === "K" ? "key" : "value"})`,
          params: `d² + d = ${fmtCount(D.d * D.d + D.d)}`, sec: "4.4"
        };
      }
      case "q_split":
      case "k_split":
      case "v_split": {
        const which = id[0].toUpperCase();
        const len = which === "Q" ? L : Lk;
        return {
          title: t(`分头：${which}`, `Split ${which} into heads`), en: "view + transpose", kind: "op",
          desc: t(`把最后一维 d 拆成 h 个头、每个头 d<sub>h</sub> = d/h = ${D.d_h} 维，再交换第 1、2 维，让头成为和 B 一样的“batch”维。只改形状，没有计算。`,
            `Splits the last dimension d into h heads of d<sub>h</sub> = d/h = ${D.d_h} dimensions each, then swaps dimensions 1 and 2 so that the heads become a "batch" dimension like B. Only the shape changes; nothing is computed.`),
          ins: [act(which, len)],
          outs: [{ name: t(`${which}（多头）`, `${which} (heads)`), shape: ["B", "h", len, "d_h"], kind: "heads" }],
          tex: String.raw`(B,${len},d)\to(B,${len},h,d_h)\to(B,h,${len},d_h)`,
          code: ".view(batch_size, -1, self.h, self.d_k).transpose(1, 2)", params: "0", sec: "4.5"
        };
      }
      case "qk":
        return {
          title: t("Q 乘 Kᵀ：打分", "Q times Kᵀ: scores"), en: "MatMul", kind: "attn",
          desc: t(`每个头里，第 i 个 query 和第 j 个 key 的点积就是分数矩阵的 (i, j) 元素。matmul 只对最后两维做矩阵乘，B、h 当作 batch。${ctx === "cross" ? "交叉注意力里分数矩阵是 T×S。" : ""}`,
            `In each head, the dot product of query i and key j is entry (i, j) of the score matrix. matmul multiplies only the last two dimensions and treats B and h as batch dimensions.${ctx === "cross" ? " In cross-attention the score matrix is T×S." : ""}`),
          ins: [{ name: "Q", shape: ["B", "h", L, "d_h"], kind: "heads" }, { name: "K", shape: ["B", "h", Lk, "d_h"], kind: "heads" }],
          outs: [{ name: "Scores", shape: ["B", "h", L, Lk], kind: "scores", ctx }],
          tex: String.raw`\text{Scores}=QK^\top`,
          code: "torch.matmul(query, key.transpose(-2, -1))", params: "0", sec: "4.4"
        };
      case "scale":
        return {
          title: t("缩放 ÷√dₕ", "Scale: ÷√dₕ"), en: "Scale", kind: "attn",
          desc: t(`除以 √d<sub>h</sub> = ${Math.sqrt(D.d_h).toFixed(D.d_h === 64 || D.d_h === 16 || D.d_h === 256 ? 0 : 2)}。q、k 各维独立、方差为 1 时，点积的方差是 d<sub>h</sub>；缩放把它拉回 1，避免 softmax 过尖、梯度过小。`,
            `Divide by √d<sub>h</sub> = ${Math.sqrt(D.d_h).toFixed(D.d_h === 64 || D.d_h === 16 || D.d_h === 256 ? 0 : 2)}. When the components of q and k are independent with variance 1, the dot product has variance d<sub>h</sub>; scaling brings it back to 1, so softmax is not too peaked and the gradients do not vanish.`),
          ins: [{ name: "Scores", shape: ["B", "h", L, Lk], kind: "scores", ctx }],
          outs: [{ name: "Scores / √dₕ", shape: ["B", "h", L, Lk], kind: "scores", ctx }],
          tex: String.raw`\text{Scores}=\frac{QK^\top}{\sqrt{d_h}}`,
          code: "/ math.sqrt(d_k)", params: "0", sec: "4.4"
        };
      case "mask":
      case "mask_in":
        return {
          title: t(`mask：${maskName}`, `Mask: ${maskName}`), en: "masked_fill", kind: "mask",
          desc: ctx === "dec"
            ? t("look-ahead mask 和 pad mask 做“且”：对角线以上（key 在 query 之后）的位置被屏蔽，填成 −1e9，softmax 后权重为 0。",
              "The look-ahead mask ANDed with the pad mask: positions above the diagonal (key after the query) are masked and filled with −1e9, so their weight is 0 after softmax.")
            : t("屏蔽源句子里 pad 所在的列（图中最后一列）：任何 query 都不应该关注 pad。被屏蔽的位置填 −1e9（相当于 −∞），不填 0 是因为 e⁰ = 1 仍会分到权重。",
              "Masks the column of the source pad (the last column): no query should attend to a pad. Masked positions are filled with −1e9 (effectively −∞), not 0, because e⁰ = 1 would still get some weight."),
          ins: [{ name: "Scores", shape: ["B", "h", L, Lk], kind: "scores", ctx }, { name: t(`${maskName}（unsqueeze(1) 后）`, `${maskName} (after unsqueeze(1))`), shape: ctx === "dec" ? ["B", 1, "T", "T"] : ["B", 1, 1, "S"], kind: "mask", ctx }],
          outs: [{ name: "Scores + M", shape: ["B", "h", L, Lk], kind: "masked", ctx }],
          tex: t(String.raw`\text{Scores}+M,\qquad M_{ij}=\begin{cases}0 & \text{允许}\\-\infty & \text{屏蔽}\end{cases}`,
            String.raw`\text{Scores}+M,\qquad M_{ij}=\begin{cases}0 & \text{allowed}\\-\infty & \text{masked}\end{cases}`),
          code: "scores.masked_fill(mask == 0, -1e9)" + (ctx === "dec" ? t("；mask 来自 make_std_mask", "; mask comes from make_std_mask") : t("；", "; ") + "src_mask = (src != pad).unsqueeze(-2)"),
          params: "0", sec: ctx === "dec" ? "4.8.2" : "4.4"
        };
      case "softmax":
        return {
          title: t("softmax：得到注意力权重 A", "softmax: attention weights A"), en: "Softmax", kind: "softmax",
          desc: t(`在最后一维（key 所在的维）上归一化：每一行非负、和为 1。${ctx === "dec" ? "屏蔽之后 A 是下三角的。" : "pad 列的权重为 0。"}格子的深浅是示意数值。`,
            `Normalizes over the last dimension (the key dimension): each row is non-negative and sums to 1. ${ctx === "dec" ? "After masking, A is lower triangular." : "The pad column gets weight 0."} The shading of the cells is illustrative.`),
          ins: [{ name: "Scores + M", shape: ["B", "h", L, Lk], kind: "masked", ctx }],
          outs: [{ name: "A", shape: ["B", "h", L, Lk], kind: "attn", ctx }],
          tex: String.raw`A=\text{softmax}(\text{Scores}+M),\qquad \textstyle\sum_j A_{ij}=1`,
          code: "p_attn = scores.softmax(dim=-1)", params: "0", sec: "4.4"
        };
      case "av":
        return {
          title: t("A 乘 V：加权平均", "A times V: weighted average"), en: "MatMul", kind: "attn",
          desc: t("输出的第 i 行是 V 的各行按 A 第 i 行的权重做的加权平均。A 在前、V 在后。",
            "Row i of the output is the average of the rows of V, weighted by row i of A. A comes first, V second."),
          ins: [{ name: "A", shape: ["B", "h", L, Lk], kind: "attn", ctx }, { name: "V", shape: ["B", "h", Lk, "d_h"], kind: "heads" }],
          outs: [{ name: "head₁ … headₕ", shape: ["B", "h", L, "d_h"], kind: "heads" }],
          tex: String.raw`\text{head}_i=A_iV_i`,
          code: "torch.matmul(p_attn, value)", params: "0", sec: "4.4"
        };
      case "concat":
        return {
          title: t("拼接所有头", "Concatenate the heads"), en: "Concat", kind: "op",
          desc: t("把头的维度换回去，再把 h 个 d<sub>h</sub> 维拼成 d 维。transpose 之后内存不连续，view 之前要 contiguous()。",
            "Swaps the head dimension back, then joins the h vectors of d<sub>h</sub> dimensions into d dimensions. After transpose the memory is not contiguous, so contiguous() is needed before view."),
          ins: [{ name: "head₁ … headₕ", shape: ["B", "h", L, "d_h"], kind: "heads" }],
          outs: [act("Concat", L)],
          tex: String.raw`(B,h,${L},d_h)\to(B,${L},h,d_h)\to(B,${L},d)`,
          code: "x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)", params: "0", sec: "4.5"
        };
      case "o_proj":
        return {
          title: t("输出投影 W<sup>O</sup>", "Output projection W<sup>O</sup>"), en: "Linear", kind: "linear",
          desc: t("一个 d×d 的 Linear，把各个头的信息混合起来；输出和注意力的输入形状相同，才能做残差相加。",
            "A d×d Linear that mixes information across the heads; the output has the same shape as the attention input, so the residual addition works."),
          ins: [act("Concat", L)], outs: [act("MultiHead", L)],
          tex: String.raw`\begin{aligned}&\text{Concat}(\text{head}_1,\dots,\text{head}_h)\,W^O\\&W^O\in\mathbb R^{d\times d}\end{aligned}`,
          code: "self.linears[-1](x)", params: `d² + d = ${fmtCount(D.d * D.d + D.d)}`, sec: "4.5"
        };
      case "a_out":
        return { title: t("注意力的输出", "Attention output"), en: "output", kind: "io", desc: t("形状和输入 X 相同，接下来进入 Add & Norm。", "Same shape as the input X; next comes Add & Norm."), ins: [], outs: [act("MultiHead", L)], tex: String.raw`\in\mathbb R^{B\times ${L}\times d}`, code: t("MultiHeadedAttention.forward 的返回值", "return value of MultiHeadedAttention.forward"), sec: "4.5" };

      // ----- FFN 内部 -----
      case "f_in":
        return { title: t("FFN 的输入", "FFN input"), en: "x", kind: "io", desc: t("上一个 Add & Norm 的输出，每个 token 一个 d 维向量。", "The output of the previous Add & Norm: one d-dimensional vector per token."), ins: [], outs: [act("x", L)], tex: String.raw`x\in\mathbb R^{B\times ${L}\times d}`, code: "PositionwiseFeedForward.forward(x)", sec: "4.6" };
      case "w1":
        return { title: t("Linear W₁：升维", "Linear W₁: expand"), en: "w_1", kind: "linear", desc: t(`把每个 token 从 d = ${D.d} 维升到 d<sub>ff</sub> = 4d = ${D.d_ff} 维，给逐位置的非线性变换更大的容量。`, `Expands each token from d = ${D.d} to d<sub>ff</sub> = 4d = ${D.d_ff} dimensions, giving the position-wise nonlinear transform more capacity.`), ins: [act("x", L)], outs: [{ name: "xW₁ + b₁", shape: ["B", L, "d_ff"], kind: "wide" }], tex: String.raw`xW_1+b_1,\qquad W_1\in\mathbb R^{d\times d_{ff}}`, code: "self.w_1 = nn.Linear(d_model, d_ff)", params: `d·d<sub>ff</sub> + d<sub>ff</sub> = ${fmtCount(D.d * D.d_ff + D.d_ff)}`, sec: "4.6" };
      case "relu":
        return { title: t("ReLU（+ dropout）", "ReLU (+ dropout)"), en: "relu", kind: "op", desc: t("逐元素 max(0, ·)。参考实现在 ReLU 之后还有一个 dropout，图里省略。", "Element-wise max(0, ·). The reference implementation also applies a dropout after the ReLU, omitted in the diagram."), ins: [{ name: "xW₁ + b₁", shape: ["B", L, "d_ff"], kind: "wide" }], outs: [{ name: "max(0, ·)", shape: ["B", L, "d_ff"], kind: "wide" }], tex: String.raw`\max(0,\,xW_1+b_1)`, code: t("self.w_1(x).relu()，self.dropout(...)", "self.w_1(x).relu(), self.dropout(...)"), params: "0", sec: "4.6" };
      case "w2":
        return { title: t("Linear W₂：降回 d 维", "Linear W₂: back to d"), en: "w_2", kind: "linear", desc: t("降回 d 维，FFN 的输出和输入形状相同，可以做残差相加。", "Projects back to d dimensions, so the FFN output has the same shape as its input and the residual addition works."), ins: [{ name: "max(0, ·)", shape: ["B", L, "d_ff"], kind: "wide" }], outs: [act("FFN(x)", L)], tex: String.raw`\begin{aligned}&\max(0,\,xW_1+b_1)\,W_2+b_2\\&W_2\in\mathbb R^{d_{ff}\times d}\end{aligned}`, code: "self.w_2 = nn.Linear(d_ff, d_model)", params: `d<sub>ff</sub>·d + d = ${fmtCount(D.d_ff * D.d + D.d)}`, sec: "4.6" };
      case "f_out":
        return { title: t("FFN 的输出", "FFN output"), en: "output", kind: "io", desc: t("接下来进入 Add & Norm。", "Next comes Add & Norm."), ins: [], outs: [act("FFN(x)", L)], tex: String.raw`\in\mathbb R^{B\times ${L}\times d}`, code: t("PositionwiseFeedForward.forward 的返回值", "return value of PositionwiseFeedForward.forward"), sec: "4.6" };

      // ----- Add & Norm 内部 -----
      case "n_res":
        return { title: t("残差：子层的输入 X", "Residual: the sublayer input X"), en: "residual", kind: "io", desc: t("子层的输入不经过任何变换，直接送到加号（残差连接）。", "The sublayer input goes straight to the addition without any transform (residual connection)."), ins: [], outs: [act("X", L)], tex: "X", code: t("SublayerConnection.forward 的参数 x", "argument x of SublayerConnection.forward"), sec: "4.6" };
      case "n_sub":
        return { title: t("子层的输出", "Sublayer output"), en: "Sublayer(X)", kind: "io", desc: t("多头注意力或 FFN 的输出，形状和 X 相同。参考实现在相加之前还有一个 dropout。", "The output of multi-head attention or the FFN, with the same shape as X. The reference implementation applies a dropout before the addition."), ins: [], outs: [act("Sublayer(X)", L)], tex: String.raw`\text{Sublayer}(X)`, code: "self.dropout(sublayer(...))", sec: "4.6" };
      case "add":
        return { title: t("残差相加", "Residual addition"), en: "Add", kind: "op", desc: t("逐元素相加。梯度可以沿这条“捷径”直接传回前面的层。", "Element-wise addition. Gradients can flow straight back to earlier layers along this shortcut."), ins: [act("X", L), act("Sublayer(X)", L)], outs: [act("X + Sublayer(X)", L)], tex: String.raw`X+\text{Sublayer}(X)`, code: "x + self.dropout(sublayer(self.norm(x)))", params: "0", sec: "4.6" };
      case "ln":
        return { title: "LayerNorm", en: "Norm", kind: "norm", desc: t(`对每个 token 的 d 维向量单独减均值、除以标准差，再乘 γ 加 β。统计量不依赖 batch，训练和推理一致（四种归一化的对比见<a href='${NN_NORM_HREF}'>神经网络基础第 10.1 节</a>的交互图）。`, `Subtracts the mean of each token's d-dimensional vector, divides by its standard deviation, then multiplies by γ and adds β. The statistics do not depend on the batch, so training and inference behave the same (four kinds of normalization are compared in the interactive figure in <a href='${NN_NORM_HREF}'>Section 10.1 of the neural network basics post</a>).`), ins: [act("X + Sublayer(X)", L)], outs: [act(t("输出", "Output"), L)], tex: t(String.raw`\begin{aligned}&\text{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta\\&\mu,\sigma^2\ \text{在每个 token 的 } d \text{ 维上统计}\end{aligned}`, String.raw`\begin{aligned}&\text{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta\\&\mu,\sigma^2\ \text{over the } d \text{ dims of each token}\end{aligned}`), code: t("LayerNorm（参考实现自己写的类，作用同 nn.LayerNorm(d)）", "LayerNorm (the reference implementation's own class, same as nn.LayerNorm(d))"), params: "2d = " + fmtCount(2 * D.d), sec: "4.6" };
      case "n_out":
        return { title: t("Add & Norm 的输出", "Add & Norm output"), en: "output", kind: "io", desc: t("送进下一个子层或下一层。", "Goes to the next sublayer or the next layer."), ins: [], outs: [act(t("输出", "Output"), L)], tex: String.raw`\in\mathbb R^{B\times ${L}\times d}`, code: t("SublayerConnection.forward 的返回值", "return value of SublayerConnection.forward"), sec: "4.6" };
      default:
        return null;
    }
  }

  // ---------- 视图：整体结构和三种展开 ----------
  const VW = 470;
  const VH = 676;
  const BW = 176;
  const BH = 32;

  function node(id, x, y, w, h, label, kind, extra) {
    return Object.assign({ id, x, y, w, h, label, kind, cx: x + w / 2 }, extra);
  }

  function vEdge(from, to, shape, extra) {
    return Object.assign({ from: from.id, to: to.id, shape, path: `M${to.cx},${from.y + from.h}V${to.y}`, lx: to.cx + 6, ly: to.y - 7 }, extra);
  }

  // 从 a 的底边到 b 的顶边，中间拐两次
  function elbow(a, ax, b, bx, shape, extra) {
    const y1 = a.y + a.h;
    const ym = Math.round((y1 + b.y) / 2);
    return Object.assign({ from: a.id, to: b.id, shape, path: `M${ax},${y1}V${ym}H${bx}V${b.y}`, lx: bx + 6, ly: b.y - 6 }, extra);
  }

  function topView() {
    const E = 30;
    const Dx = 264;
    const n = {};
    const put = (id, x, y, label, kind, extra) => (n[id] = node(id, x, y, BW, BH, label, kind, extra));
    put("src_ids", E, 14, t("源句子 src", "Source src"), "io", { tokens: "src" });
    put("src_emb", E, 64, "Embedding ×√d", "embed");
    put("src_pe", E, 112, t("+ 位置编码", "+ Positional encoding"), "embed");
    put("enc_attn", E, 174, t("多头自注意力", "Self-attention"), "attn", { expand: "attn:enc" });
    put("enc_an1", E, 222, "Add & Norm", "norm", { expand: "addnorm:enc" });
    put("enc_ffn", E, 270, t("前馈网络 FFN", "Feed-forward (FFN)"), "ffn", { expand: "ffn:enc" });
    put("enc_an2", E, 318, "Add & Norm", "norm", { expand: "addnorm:enc" });
    put("enc_norm", E, 386, "LayerNorm → memory", "norm");
    put("tgt_ids", Dx, 14, t("目标句子 tgt", "Target tgt"), "io", { tokens: "tgt" });
    put("tgt_emb", Dx, 64, "Embedding ×√d", "embed");
    put("tgt_pe", Dx, 112, t("+ 位置编码", "+ Positional encoding"), "embed");
    put("dec_attn", Dx, 174, t("带 mask 的自注意力", "Masked self-attention"), "attn", { expand: "attn:dec" });
    put("dec_an1", Dx, 222, "Add & Norm", "norm", { expand: "addnorm:dec" });
    put("dec_cross", Dx, 270, t("交叉注意力", "Cross-attention"), "attn", { expand: "attn:cross" });
    put("dec_an2", Dx, 318, "Add & Norm", "norm", { expand: "addnorm:dec" });
    put("dec_ffn", Dx, 366, t("前馈网络 FFN", "Feed-forward (FFN)"), "ffn", { expand: "ffn:dec" });
    put("dec_an3", Dx, 414, "Add & Norm", "norm", { expand: "addnorm:dec" });
    put("dec_norm", Dx, 482, "LayerNorm", "norm");
    put("gen_proj", Dx, 530, t("Linear → 词表", "Linear → vocabulary"), "gen");
    put("gen_softmax", Dx, 578, "log_softmax", "softmax");
    n.out = node("out", Dx, 628, BW, 36, t("预测下一个 token", "Next token"), "io", { tokens: "out" });
    const containers = [
      node("enc_layer", E - 18, 152, BW + 36, 216, t("Encoder 层", "Encoder layer"), "container", { rep: "×L", side: "enc" }),
      node("dec_layer", Dx - 18, 152, BW + 36, 312, t("Decoder 层", "Decoder layer"), "container", { rep: "×L", side: "dec" })
    ];
    const S3 = ["B", "S", "d"];
    const T3 = ["B", "T", "d"];
    const edges = [
      vEdge(n.src_ids, n.src_emb, ["B", "S"]),
      vEdge(n.src_emb, n.src_pe, S3),
      vEdge(n.src_pe, n.enc_attn, S3),
      vEdge(n.enc_attn, n.enc_an1, S3),
      vEdge(n.enc_an1, n.enc_ffn, S3),
      vEdge(n.enc_ffn, n.enc_an2, S3),
      vEdge(n.enc_an2, n.enc_norm, S3, { ly: n.enc_norm.y - 8 }),
      vEdge(n.tgt_ids, n.tgt_emb, ["B", "T"]),
      vEdge(n.tgt_emb, n.tgt_pe, T3),
      vEdge(n.tgt_pe, n.dec_attn, T3),
      vEdge(n.dec_attn, n.dec_an1, T3),
      vEdge(n.dec_an1, n.dec_cross, T3),
      vEdge(n.dec_cross, n.dec_an2, T3),
      vEdge(n.dec_an2, n.dec_ffn, T3),
      vEdge(n.dec_ffn, n.dec_an3, T3),
      vEdge(n.dec_an3, n.dec_norm, T3, { ly: n.dec_norm.y - 8 }),
      vEdge(n.dec_norm, n.gen_proj, T3),
      vEdge(n.gen_proj, n.gen_softmax, ["B", "T", "V"]),
      vEdge(n.gen_softmax, n.out, ["B", "T", "V"]),
      // memory：从 Encoder 的最后一层 LayerNorm 送到交叉注意力
      { from: "enc_norm", to: "dec_cross", path: `M${E + BW},${n.enc_norm.y + 16}H238V${n.dec_cross.y + 16}H${Dx}`, memory: true }
    ];
    // 残差：Encoder 画在左边，Decoder 画在右边（左边留给 memory）
    const res = (sub, an, left) => {
      const y0 = sub.y - 3;
      const xr = left ? sub.x - 10 : sub.x + BW + 10;
      const xe = left ? sub.x : sub.x + BW;
      return { from: sub.id, to: an.id, path: `M${sub.cx},${y0}H${xr}V${an.y + 16}H${xe}`, residual: true, dot: [sub.cx, y0] };
    };
    edges.push(res(n.enc_attn, n.enc_an1, true), res(n.enc_ffn, n.enc_an2, true));
    edges.push(res(n.dec_attn, n.dec_an1, false), res(n.dec_cross, n.dec_an2, false), res(n.dec_ffn, n.dec_an3, false));
    const deco = `<text class="tx-memlabel" transform="translate(231 ${(n.dec_cross.y + n.enc_norm.y) / 2 + 22}) rotate(-90)" text-anchor="middle">memory → K, V</text>`;
    return { id: "top", nodes: n, containers, edges, deco };
  }

  function attnView(ctx) {
    const n = {};
    const L = seqOf(ctx);
    const Lk = ctx === "dec" ? "T" : "S";
    const cq = 100;
    const ck = 235;
    const cv = 370;
    const w = 120;
    if (ctx === "cross") {
      n.in_x = node("in_x", 40, 24, 120, 34, t("x（Decoder）", "x (Decoder)"), "io");
      n.in_mem = node("in_mem", 175, 24, 255, 34, t("memory（Encoder 输出）", "memory (Encoder output)"), "io");
    } else {
      n.in_x = node("in_x", 135, 24, 200, 34, ctx === "enc" ? t("X（Encoder 子层输入）", "X (Encoder sublayer input)") : t("X（Decoder 子层输入）", "X (Decoder sublayer input)"), "io");
    }
    n.q_proj = node("q_proj", cq - w / 2, 96, w, BH, "Linear → Q", "linear");
    n.k_proj = node("k_proj", ck - w / 2, 96, w, BH, "Linear → K", "linear");
    n.v_proj = node("v_proj", cv - w / 2, 96, w, BH, "Linear → V", "linear");
    n.q_split = node("q_split", cq - w / 2, 156, w, BH, t("分头", "Split heads"), "op");
    n.k_split = node("k_split", ck - w / 2, 156, w, BH, t("分头", "Split heads"), "op");
    n.v_split = node("v_split", cv - w / 2, 156, w, BH, t("分头", "Split heads"), "op");
    n.qk = node("qk", 40, 224, 210, BH, "Q · Kᵀ", "attn");
    n.scale = node("scale", 40, 276, 210, BH, "÷ √dₕ", "attn");
    n.mask = node("mask", 40, 328, 210, BH, "Mask", "mask");
    n.mask_in = node("mask_in", 262, 328, 88, BH, ctx === "dec" ? "tgt_mask" : "src_mask", "mask", { small: true });
    n.softmax = node("softmax", 40, 380, 210, BH, "softmax", "softmax");
    n.av = node("av", 40, 442, 390, BH, "A · V", "attn");
    n.concat = node("concat", 135, 518, 200, BH, t("拼接 Concat", "Concat"), "op");
    n.o_proj = node("o_proj", 135, 572, 200, BH, t("输出投影 Linear", "Output projection"), "linear");
    n.a_out = node("a_out", 135, 628, 200, 34, t("输出", "Output"), "io");
    const qShape = ["B", L, "d"];
    const kShape = ["B", Lk, "d"];
    const edges = [];
    if (ctx === "cross") {
      edges.push(vEdge(n.in_x, n.q_proj, qShape));
      edges.push(elbow(n.in_mem, n.in_mem.cx, n.k_proj, ck, kShape));
      edges.push(elbow(n.in_mem, n.in_mem.cx, n.v_proj, cv, kShape));
    } else {
      edges.push(elbow(n.in_x, n.in_x.cx, n.q_proj, cq, qShape));
      edges.push(vEdge(n.in_x, n.k_proj, kShape));
      edges.push(elbow(n.in_x, n.in_x.cx, n.v_proj, cv, kShape));
    }
    edges.push(vEdge(n.q_proj, n.q_split, qShape), vEdge(n.k_proj, n.k_split, kShape), vEdge(n.v_proj, n.v_split, kShape));
    edges.push({ from: "q_split", to: "qk", shape: ["B", "h", L, "d_h"], path: `M${cq},188V224`, lx: cq + 6, ly: 217 });
    edges.push({ from: "k_split", to: "qk", shape: ["B", "h", Lk, "d_h"], path: `M${ck},188V224`, lx: ck + 6, ly: 217 });
    edges.push(vEdge(n.qk, n.scale, ["B", "h", L, Lk]));
    edges.push(vEdge(n.scale, n.mask, ["B", "h", L, Lk]));
    edges.push({ from: "mask_in", to: "mask", path: `M262,344H250`, side: true });
    edges.push(vEdge(n.mask, n.softmax, ["B", "h", L, Lk]));
    edges.push({ from: "softmax", to: "av", shape: ["B", "h", L, Lk], path: `M145,412V442`, lx: 151, ly: 436 });
    edges.push({ from: "v_split", to: "av", shape: ["B", "h", Lk, "d_h"], path: `M${cv},188V442`, lx: cv + 6, ly: 436 });
    edges.push(vEdge(n.av, n.concat, ["B", "h", L, "d_h"]));
    edges.push(vEdge(n.concat, n.o_proj, ["B", L, "d"]));
    edges.push(vEdge(n.o_proj, n.a_out, ["B", L, "d"]));
    // h 个头并行：后面再画两层“影子”
    const deco =
      `<rect class="tx-heads tx-heads-shadow" x="38" y="198" width="408" height="292" rx="12"/>` +
      `<rect class="tx-heads tx-heads-shadow" x="33" y="203" width="408" height="292" rx="12"/>` +
      `<rect class="tx-heads" x="28" y="208" width="408" height="292" rx="12"/>` +
      `<text class="tx-heads-label" x="40" y="492">${t("每个头单独计算，h 个头并行（×h）", "Computed per head, h heads in parallel (×h)")}</text>`;
    const title = EN
      ? { enc: "Encoder multi-head self-attention", dec: "Decoder masked multi-head self-attention", cross: "Decoder cross-attention" }[ctx]
      : { enc: "Encoder 的多头自注意力", dec: "Decoder 带 mask 的多头自注意力", cross: "Decoder 的交叉注意力" }[ctx];
    return { id: `attn:${ctx}`, ctx, nodes: n, containers: [], edges, deco, title };
  }

  function ffnView(ctx) {
    const L = seqOf(ctx);
    const n = {};
    const x = 60;
    const w = 210;
    n.f_in = node("f_in", x, 96, w, 34, "x", "io");
    n.w1 = node("w1", x, 196, w, BH, t("Linear W₁：升到 4d 维", "Linear W₁: up to 4d"), "linear");
    n.relu = node("relu", x, 296, w, BH, "ReLU", "op");
    n.w2 = node("w2", x, 396, w, BH, t("Linear W₂：降回 d 维", "Linear W₂: back to d"), "linear");
    n.f_out = node("f_out", x, 496, w, 34, "FFN(x)", "io");
    const edges = [
      vEdge(n.f_in, n.w1, ["B", L, "d"], { glyph: { shape: ["B", L, "d"], kind: "act" } }),
      vEdge(n.w1, n.relu, ["B", L, "d_ff"], { glyph: { shape: ["B", L, "d_ff"], kind: "wide" } }),
      vEdge(n.relu, n.w2, ["B", L, "d_ff"], { glyph: { shape: ["B", L, "d_ff"], kind: "wide" } }),
      vEdge(n.w2, n.f_out, ["B", L, "d"], { glyph: { shape: ["B", L, "d"], kind: "act" } })
    ];
    const deco = EN
      ? `<text class="tx-note tx-note-strong" x="318" y="62">Tensor shapes</text>` +
        `<text class="tx-note" x="318" y="80">row = token</text>` +
        `<text class="tx-note" x="318" y="96">width ∝ √dim</text>` +
        `<text class="tx-note" x="${VW / 2}" y="590" text-anchor="middle">Each position (row) goes through the same FFN on its own</text>`
      : `<text class="tx-note tx-note-strong" x="318" y="78">张量的形状</text>` +
        `<text class="tx-note" x="318" y="96">行 = token，宽 ∝ √维数</text>` +
        `<text class="tx-note" x="${VW / 2}" y="590" text-anchor="middle">每个位置（每一行）独立经过同一个 FFN，位置之间不交互</text>`;
    const title = EN ? `${ctx === "enc" ? "Encoder" : "Decoder"} feed-forward network` : ctx === "enc" ? "Encoder 的前馈网络" : "Decoder 的前馈网络";
    return { id: `ffn:${ctx}`, ctx, nodes: n, containers: [], edges, deco, title, glyphs: 318 };
  }

  function addnormView(ctx) {
    const L = seqOf(ctx);
    const n = {};
    n.n_res = node("n_res", 40, 120, 160, 34, t("X（残差）", "X (residual)"), "io");
    n.n_sub = node("n_sub", 270, 120, 160, 34, "Sublayer(X)", "io");
    n.add = node("add", 215, 236, 40, 40, "+", "op", { circle: true });
    n.ln = node("ln", 135, 330, 200, BH, "LayerNorm", "norm");
    n.n_out = node("n_out", 135, 424, 200, 34, t("输出", "Output"), "io");
    const S = ["B", L, "d"];
    const edges = [
      { from: "n_res", to: "add", shape: S, path: `M120,154V256H215`, lx: 126, ly: 206 },
      { from: "n_sub", to: "add", shape: S, path: `M350,154V256H255`, lx: 356, ly: 206 },
      { from: "add", to: "ln", shape: S, path: `M235,276V330`, lx: 241, ly: 322 },
      vEdge(n.ln, n.n_out, S)
    ];
    const deco =
      `<rect class="tx-callout" x="40" y="500" width="390" height="112" rx="10"/>` +
      `<text class="tx-note" x="56" y="526"><tspan class="tx-note-strong">${t("图里是原论文的 Post-LN：", "Diagram: Post-LN, as in the original paper")}</tspan></text>` +
      `<text class="tx-note tx-mono" x="56" y="546">X = LayerNorm(X + Sublayer(X))</text>` +
      `<text class="tx-note" x="56" y="574"><tspan class="tx-note-strong">${t("参考实现是 Pre-LN（训练更稳）：", "Reference code: Pre-LN (more stable training)")}</tspan></text>` +
      `<text class="tx-note tx-mono" x="56" y="594">X = X + Dropout(Sublayer(LayerNorm(X)))</text>`;
    return { id: `addnorm:${ctx}`, ctx, nodes: n, containers: [], edges, deco, title: "Add & Norm" };
  }

  function makeView(id) {
    if (id === "top") return topView();
    const [type, ctx] = id.split(":");
    if (type === "attn") return attnView(ctx);
    if (type === "ffn") return ffnView(ctx);
    return addnormView(ctx);
  }

  // 节点 id 所属的上下文（enc / dec / cross），用来算 shape
  function ctxOf(view, id) {
    if (view.ctx) return view.ctx;
    if (/^(src|enc)/.test(id)) return "enc";
    return "dec";
  }

  // ---------- 一次前向的步骤 ----------
  // [视图, 面板显示的节点, 高亮的节点（默认同前者）, 说明]
  const STEPS = [
    ["top", "src_ids", null, t("源句子切成 S = 7 个 token（最后一个是补齐用的 pad），每个 token 是词表里的一个整数 id。",
      "The source sentence is split into S = 7 tokens (the last one is padding); each token is an integer id in the vocabulary.")],
    ["top", "src_emb", null, t("查表把每个 id 变成一个 d 维向量，再乘以 √d。", "A table lookup turns each id into a d-dimensional vector, which is multiplied by √d.")],
    ["top", "src_pe", null, t("加上位置编码，形状不变。这就是第 1 个 Encoder 层的输入 X。", "Add the positional encoding; the shape is unchanged. This is the input X to Encoder layer 1.")],
    ["top", "enc_attn", null, t("Encoder 第 1 层的第一个子层：多头自注意力。下一步展开它的内部。", "The first sublayer of Encoder layer 1: multi-head self-attention. The next step opens it up.")],
    ["attn:enc", "q_proj", ["q_proj", "k_proj", "v_proj"], t("X 分三路，分别经过 W<sup>Q</sup>、W<sup>K</sup>、W<sup>V</sup> 三个 d×d 的 Linear，得到 Q、K、V。",
      "X splits into three paths through the d×d Linear layers W<sup>Q</sup>, W<sup>K</sup> and W<sup>V</sup>, giving Q, K and V.")],
    ["attn:enc", "q_split", ["q_split", "k_split", "v_split"], t("把最后一维 d 拆成 h 个头、每个头 d<sub>h</sub> 维，再把头的维度换到前面：(B, S, d) → (B, h, S, d<sub>h</sub>)。",
      "Split the last dimension d into h heads of d<sub>h</sub> dimensions, and move the head dimension forward: (B, S, d) → (B, h, S, d<sub>h</sub>).")],
    ["attn:enc", "qk", null, t("每个头里 Q 乘 K<sup>⊤</sup>，得到 S×S 的分数：第 i 行是第 i 个 token 对所有 token 的打分。",
      "In each head, Q times K<sup>⊤</sup> gives S×S scores: row i holds token i's scores for all tokens.")],
    ["attn:enc", "scale", null, t("除以 √d<sub>h</sub>，把点积的方差拉回 1，避免 softmax 过尖。", "Divide by √d<sub>h</sub> to bring the variance of the dot products back to 1, so softmax is not too peaked.")],
    ["attn:enc", "mask", ["mask", "mask_in"], t("src_mask 屏蔽 pad 所在的列（最后一列），这些位置填成 −1e9。", "src_mask masks the pad column (the last column); those positions are filled with −1e9.")],
    ["attn:enc", "softmax", null, t("对每一行做 softmax：每行和为 1，pad 列的权重变成 0。", "Softmax over each row: every row sums to 1, and the pad column gets weight 0.")],
    ["attn:enc", "av", null, t("注意力权重 A 乘 V：每个 token 的输出是所有 V 行的加权平均。", "The attention weights A times V: each token's output is a weighted average of all rows of V.")],
    ["attn:enc", "concat", null, t("把 h 个头的结果拼回来：(B, h, S, d<sub>h</sub>) → (B, S, d)。", "Concatenate the h heads: (B, h, S, d<sub>h</sub>) → (B, S, d).")],
    ["attn:enc", "o_proj", null, t("最后经过输出投影 W<sup>O</sup>，多头自注意力的输出和输入形状相同。", "Finally the output projection W<sup>O</sup>; the output of multi-head self-attention has the same shape as its input.")],
    ["top", "enc_an1", null, t("残差相加，再做 LayerNorm。", "Residual addition, then LayerNorm.")],
    ["ffn:enc", "w1", null, t("前馈网络的第一个 Linear 把每个 token 从 d 维升到 d<sub>ff</sub> = 4d 维。", "The first Linear of the feed-forward network expands each token from d to d<sub>ff</sub> = 4d dimensions.")],
    ["ffn:enc", "relu", null, t("ReLU 逐元素做非线性。", "ReLU applies an element-wise nonlinearity.")],
    ["ffn:enc", "w2", null, t("第二个 Linear 降回 d 维。每个位置独立计算，位置之间不交互。", "The second Linear projects back to d dimensions. Each position is computed independently; positions do not interact.")],
    ["top", "enc_an2", null, t("再一次残差相加和 LayerNorm，第 1 个 Encoder 层结束，输出仍是 (B, S, d)。", "Another residual addition and LayerNorm end Encoder layer 1; the output is still (B, S, d).")],
    ["top", "enc_layer", null, t("同样结构的层再重复 L − 1 次（参数不共享），形状始终不变。", "Layers with the same structure repeat L − 1 more times (parameters not shared); the shape never changes.")],
    ["top", "enc_norm", null, t("最后补一层 LayerNorm，输出就是 memory，交给 Decoder 的每一层。", "A final LayerNorm; its output is memory, which goes to every Decoder layer.")],
    ["top", "tgt_ids", null, t("Decoder 的输入是右移一位的目标句子：以 &lt;bos&gt; 开头，T = 6。训练时整句一起送进去（teacher forcing）。",
      "The Decoder input is the target sentence shifted right by one: it starts with &lt;bos&gt;, T = 6. During training the whole sentence goes in at once (teacher forcing).")],
    ["top", "tgt_emb", null, t("目标语言的 Embedding，同样乘以 √d。", "The target-language embedding, also multiplied by √d.")],
    ["top", "tgt_pe", null, t("加上位置编码，得到 Decoder 第 1 层的输入。", "Add the positional encoding to get the input to Decoder layer 1.")],
    ["top", "dec_attn", null, t("Decoder 第 1 层的第一个子层：带 mask 的多头自注意力，结构和 Encoder 的一样，区别在 mask。",
      "The first sublayer of Decoder layer 1: masked multi-head self-attention. Same structure as in the Encoder; only the mask differs.")],
    ["attn:dec", "q_proj", ["q_proj", "k_proj", "v_proj", "q_split", "k_split", "v_split"], t("投影和分头与 Encoder 相同，只是长度换成 T。", "Projection and head splitting are the same as in the Encoder, with length T instead.")],
    ["attn:dec", "qk", ["qk", "scale"], t("打分并缩放，分数矩阵是 T×T。", "Score and scale; the score matrix is T×T.")],
    ["attn:dec", "mask", ["mask", "mask_in"], t("tgt_mask 屏蔽对角线以上的位置：第 i 个 token 只能看到自己和之前的 token（look-ahead mask）。",
      "tgt_mask masks the positions above the diagonal: token i can only see itself and earlier tokens (look-ahead mask).")],
    ["attn:dec", "softmax", null, t("softmax 之后每一行只在自己和之前的位置上有权重，A 是下三角的。", "After softmax each row has weight only on its own and earlier positions, so A is lower triangular.")],
    ["attn:dec", "o_proj", ["av", "concat", "o_proj"], t("乘 V、拼接、输出投影都和 Encoder 相同，输出 (B, T, d)。", "Multiplying by V, concatenation and the output projection are the same as in the Encoder; the output is (B, T, d).")],
    ["top", "dec_an1", null, t("残差相加和 LayerNorm。", "Residual addition and LayerNorm.")],
    ["top", "dec_cross", null, t("第二个子层是交叉注意力：Q 来自 Decoder，K、V 来自 Encoder 的输出 memory。", "The second sublayer is cross-attention: Q comes from the Decoder, K and V from the Encoder output memory.")],
    ["attn:cross", "q_proj", ["in_x", "q_proj"], t("Q 由 Decoder 一侧的 x 投影得到，长度是 T。", "Q is projected from x on the Decoder side, with length T.")],
    ["attn:cross", "k_proj", ["in_mem", "k_proj", "v_proj"], t("K、V 由 memory 投影得到，长度是源句子的 S。每一层 Decoder 用的都是同一个 memory。",
      "K and V are projected from memory, with the source length S. Every Decoder layer uses the same memory.")],
    ["attn:cross", "qk", ["q_split", "k_split", "qk", "scale"], t("分头、打分、缩放，分数矩阵是 T×S：每个目标位置对每个源 token 打分。",
      "Split heads, score and scale; the score matrix is T×S: each target position scores every source token.")],
    ["attn:cross", "mask", ["mask", "mask_in"], t("交叉注意力用 src_mask，屏蔽源句子的 pad 列。", "Cross-attention uses src_mask, which masks the pad column of the source sentence.")],
    ["attn:cross", "softmax", null, t("每个目标 token 在源句子上的注意力分布（示意数值：对角线附近较大，类似词对齐）。",
      "Each target token's attention distribution over the source sentence (illustrative values: larger near the diagonal, like a word alignment).")],
    ["attn:cross", "o_proj", ["av", "concat", "o_proj"], t("乘 V、拼接、输出投影，输出回到 (B, T, d)。", "Multiply by V, concatenate and project; the output is back to (B, T, d).")],
    ["top", "dec_an2", null, t("残差相加和 LayerNorm。", "Residual addition and LayerNorm.")],
    ["top", "dec_ffn", null, t("前馈网络，和 Encoder 中的结构相同。", "The feed-forward network, with the same structure as in the Encoder.")],
    ["top", "dec_an3", null, t("残差相加和 LayerNorm，第 1 个 Decoder 层结束。", "Residual addition and LayerNorm end Decoder layer 1.")],
    ["top", "dec_layer", null, t("Decoder 层同样重复 L 次，每层的交叉注意力都读同一个 memory。", "Decoder layers also repeat L times, and the cross-attention in every layer reads the same memory.")],
    ["top", "dec_norm", null, t("最后补一层 LayerNorm。", "A final LayerNorm.")],
    ["top", "gen_proj", null, t("Generator 的 Linear 把 d 维投影到词表大小 |𝒱|。", "The Generator's Linear projects d dimensions to the vocabulary size |𝒱|.")],
    ["top", "gen_softmax", null, t("log_softmax 得到每个位置在整个词表上的 log 概率。", "log_softmax gives each position's log probabilities over the whole vocabulary.")],
    ["top", "out", null, t("位置 i 的分布预测第 i + 1 个 token：训练时和 tgt[:, 1:] 比较算损失；推理时只取最后一个位置。前向走完了。",
      "The distribution at position i predicts token i + 1: training compares it with tgt[:, 1:] for the loss; inference uses only the last position. The forward pass is complete.")]
  ];

  const INTRO = t("点击任意模块查看输入输出的形状、公式和代码；带 <b>+</b> 的模块可以展开内部。也可以点「下一步」，按数据流动的顺序走完一次前向。",
    "Click any module to see its input and output shapes, formula and code; modules marked <b>+</b> can be expanded. Or click “Next” to walk through one forward pass in the order the data flows.");

  // ---------- 组件 ----------
  let uid = 0;

  function init(root) {
    uid += 1;
    const mk = `txa${uid}`;
    const state = { view: "top", sel: null, step: -1, numeric: false, d: 512, h: 8, timer: null };
    let D = makeDims(state.d, state.h);
    let view = makeView("top");
    let lastPacket = null;

    root.classList.add("tx");
    root.innerHTML = `
      <div class="tx-toolbar">
        <div class="tx-steps" role="group" aria-label="${t("逐步前向", "Step through the forward pass")}">
          <button type="button" class="viz-btn" data-act="prev" aria-label="${t("上一步", "Previous step")}">${t("◀ 上一步", "◀ Previous")}</button>
          <button type="button" class="viz-btn viz-btn--primary" data-act="next" aria-label="${t("下一步", "Next step")}">${t("下一步 ▶", "Next ▶")}</button>
          <button type="button" class="viz-btn" data-act="play" aria-label="${t("自动播放", "Autoplay")}">${t("自动播放", "Autoplay")}</button>
          <button type="button" class="viz-btn viz-btn--ghost" data-act="reset" aria-label="${t("重置", "Reset")}">${t("重置", "Reset")}</button>
        </div>
        <div class="tx-params">
          <label>d <select data-param="d"><option>256</option><option selected>512</option><option>1024</option></select></label>
          <label>h <select data-param="h"><option>4</option><option selected>8</option><option>16</option></select></label>
          <label class="tx-check"><input type="checkbox" data-param="numeric"> ${t("显示数字", "Show numbers")}</label>
        </div>
      </div>
      <div class="tx-progress" aria-hidden="true"><span></span></div>
      <div class="tx-narr" aria-live="polite"></div>
      <div class="tx-body">
        <div class="tx-diagram">
          <div class="tx-crumb"></div>
          <svg class="tx-svg" viewBox="0 0 ${VW} ${VH}" role="group" aria-label="${t("Transformer 结构图", "Transformer architecture diagram")}"></svg>
        </div>
        <div class="tx-panel"></div>
      </div>
      <div class="tx-legend">
        <span class="tx-k-embed"><i></i>${t("Embedding / 位置编码", "Embedding / positional encoding")}</span>
        <span class="tx-k-attn"><i></i>${t("注意力", "Attention")}</span>
        <span class="tx-k-linear"><i></i>${t("Linear（有参数）", "Linear (learned weights)")}</span>
        <span class="tx-k-norm"><i></i>Add &amp; Norm</span>
        <span class="tx-k-op"><i></i>${t("只改形状 / 逐元素", "Reshape / element-wise")}</span>
        <span class="tx-k-mask"><i></i>mask</span>
        <span class="tx-k-softmax"><i></i>softmax</span>
        <span class="tx-dims"></span>
      </div>`;

    const svg = root.querySelector(".tx-svg");
    const panel = root.querySelector(".tx-panel");
    const narr = root.querySelector(".tx-narr");
    const crumb = root.querySelector(".tx-crumb");
    const bar = root.querySelector(".tx-progress span");
    const playBtn = root.querySelector('[data-act="play"]');
    const dimsEl = root.querySelector(".tx-dims");

    function hlSet() {
      if (state.step < 0) return null;
      const st = STEPS[state.step];
      return new Set(st[2] || [st[1]]);
    }

    function renderDiagram() {
      const hl = hlSet();
      const on = (id) => (hl ? hl.has(id) : false);
      let s = `<defs><marker id="${mk}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,1L10,5L0,9z" class="tx-arrowhead"/></marker>` +
        `<marker id="${mk}h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,1L10,5L0,9z" class="tx-arrowhead is-hot"/></marker></defs>`;
      view.containers.forEach((c) => {
        const cls = `tx-container tx-node${state.sel === c.id ? " is-sel" : ""}${on(c.id) ? " is-step" : ""}`;
        s += `<g class="${cls}" data-node="${c.id}" tabindex="0" role="button" aria-label="${esc(c.label)}">` +
          `<rect x="${c.x}" y="${c.y}" width="${c.w}" height="${c.h}" rx="14"/>` +
          `<text class="tx-container-label" x="${c.x + 12}" y="${c.y + 15}">${esc(c.label)}</text>` +
          `<text class="tx-container-rep" x="${c.x + c.w - 12}" y="${c.y + c.h - 9}" text-anchor="end">${t(`×L（L = ${D.L}）`, `×L (L = ${D.L})`)}</text></g>`;
      });
      s += view.deco || "";
      view.edges.forEach((e) => {
        const hot = hl && hl.has(e.to) && !e.residual;
        const cls = `tx-edge${e.residual ? " tx-edge--res" : ""}${e.memory ? " tx-edge--mem" : ""}${hot ? " is-hot" : ""}`;
        s += `<path class="${cls}" d="${e.path}" marker-end="url(#${mk}${hot ? "h" : ""})"/>`;
        if (e.dot) s += `<circle class="tx-dot" cx="${e.dot[0]}" cy="${e.dot[1]}" r="2.6"/>`;
      });
      view.edges.forEach((e) => {
        if (!e.shape) return;
        s += `<text class="tx-elabel" x="${e.lx}" y="${e.ly}"${e.anchor ? ` text-anchor="${e.anchor}"` : ""}>${shapeSvg(e.shape, D, state.numeric)}</text>`;
        if (view.glyphs && e.glyph) {
          const g = glyph(e.glyph, D, false);
          const y = (view.nodes[e.from].y + view.nodes[e.from].h + view.nodes[e.to].y) / 2 - g.h / 2 + 5;
          const last = e.glyph.shape[e.glyph.shape.length - 1];
          s += `<g class="tx-edge-glyph" transform="translate(${view.glyphs} ${y.toFixed(1)})">${g.svg}</g>` +
            `<text class="tx-elabel" x="${view.glyphs}" y="${(y - 5).toFixed(1)}">${symValueSvg(last, D)}</text>`;
        }
      });
      Object.values(view.nodes).forEach((n) => {
        const cls = `tx-node tx-k-${n.kind}${state.sel === n.id ? " is-sel" : ""}${on(n.id) ? " is-step" : ""}${n.small ? " is-small" : ""}`;
        s += `<g class="${cls}" data-node="${n.id}" tabindex="0" role="button" aria-label="${esc(n.label)}">`;
        if (n.circle) {
          s += `<circle class="tx-box" cx="${n.cx}" cy="${n.y + n.h / 2}" r="${n.w / 2}"/>` +
            `<text class="tx-label tx-plus" x="${n.cx}" y="${n.y + n.h / 2 + 7}" text-anchor="middle">+</text>`;
        } else {
          s += `<rect class="tx-box" x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="8"/>`;
          if (n.tokens) {
            const toks = n.tokens === "src" ? SRC : n.tokens === "tgt" ? TGT : null;
            const lx = n.x + 10;
            s += `<text class="tx-label" x="${lx}" y="${n.y + n.h / 2 + 4.5}">${esc(n.label)}</text>`;
            if (toks) {
              const cw = 7;
              const x0 = n.x + n.w - 10 - toks.length * cw;
              toks.forEach((t, i) => {
                s += `<rect class="g-cell ${n.tokens === "src" && i === toks.length - 1 ? "g-pad" : "g-id"}" x="${x0 + i * cw}" y="${n.y + n.h / 2 - 3.5}" width="${cw}" height="7"><title${EN && n.tokens === "tgt" ? ' lang="zh-CN"' : ""}>${esc(t)}</title></rect>`;
              });
            } else {
              const heights = [5, 14, 4, 7, 3, 10, 4];
              heights.forEach((hh, i) => {
                s += `<rect class="tx-bar" x="${n.x + n.w - 52 + i * 6}" y="${n.y + n.h - 8 - hh}" width="4" height="${hh}"/>`;
              });
            }
          } else {
            const tx = n.expand ? n.cx - 8 : n.cx;
            s += `<text class="tx-label" x="${tx}" y="${n.y + n.h / 2 + 4.5}" text-anchor="middle">${esc(n.label)}</text>`;
          }
          if (n.expand) {
            const ex = n.x + n.w - 15;
            const ey = n.y + n.h / 2;
            s += `<g class="tx-expand" data-expand="${n.expand}" role="button" aria-label="${t(`展开${esc(n.label)}的内部`, `Expand ${esc(n.label)}`)}"><circle cx="${ex}" cy="${ey}" r="8.5"/><path d="M${ex - 4},${ey}H${ex + 4}M${ex},${ey - 4}V${ey + 4}"/></g>`;
          }
        }
        s += `</g>`;
      });
      s += `<g class="tx-packet" aria-hidden="true"></g>`;
      svg.innerHTML = s;
      if (EN) fitLabels();
      placePacket();
    }

    // 英文模块名比中文长：放不下框（手机上字号更大）时缩小这一个标签的字号
    function fitLabels() {
      Object.values(view.nodes).forEach((n) => {
        if (n.circle) return;
        const lab = svg.querySelector(`[data-node="${n.id}"] > .tx-label`);
        if (!lab) return;
        lab.style.fontSize = "";
        const w = lab.getComputedTextLength();
        if (!w) return;
        let room = n.w - 16;
        if (n.expand) room = n.w - 38;
        if (n.tokens) room = n.w - (n.tokens === "out" ? 66 : 76);
        if (w > room) lab.style.fontSize = `${(parseFloat(getComputedStyle(lab).fontSize) * room / w).toFixed(2)}px`;
      });
    }

    // 数据流动：当前步骤的输入张量从上一个模块滑到当前模块的上方
    function placePacket() {
      const pk = svg.querySelector(".tx-packet");
      if (state.step < 0) {
        lastPacket = null;
        return;
      }
      const st = STEPS[state.step];
      const target = view.nodes[st[1]];
      const inf = info(st[1], ctxOf(view, st[1]), D);
      const t = inf && (inf.ins[0] || inf.outs[0]);
      if (!target || !t) {
        lastPacket = null;
        return;
      }
      const g = glyph(t, D, true);
      const pad = 3;
      pk.innerHTML = `<rect class="tx-packet-bg" x="${-pad}" y="${-pad}" width="${g.w + 2 * pad}" height="${g.h + 2 * pad}" rx="3"/>${g.svg}`;
      // 放在进入当前模块的那条边的左边，竖直方向对准两个框之间的空隙；
      // 最多盖住上下两个框各 8px（框里的文字在中间，不会被挡住），放不下就缩小
      const inEdge = view.edges.find((e) => e.to === target.id && !e.residual && view.nodes[e.from]);
      const above = inEdge ? view.nodes[inEdge.from].y + view.nodes[inEdge.from].h : target.y - 16;
      const gap = Math.max(12, target.y - above);
      const k = Math.min(1, (gap + 16) / (g.h + 2 * pad));
      const x = Math.max(4, target.cx - 6 - (g.w + pad) * k);
      const y = Math.max(4, (above + target.y) / 2 - (g.h / 2) * k);
      const at = (px, py) => `translate(${px.toFixed(1)}px, ${py.toFixed(1)}px) scale(${k.toFixed(3)})`;
      if (lastPacket && lastPacket.view === view.id) {
        pk.style.transition = "none";
        pk.style.transform = lastPacket.transform;
        pk.getBoundingClientRect();
        pk.style.transition = "";
      } else {
        pk.style.transition = "none";
        pk.style.opacity = "0";
        pk.style.transform = at(x, y - 14);
        pk.getBoundingClientRect();
        pk.style.transition = "";
        pk.style.opacity = "1";
      }
      pk.style.transform = at(x, y);
      lastPacket = { view: view.id, transform: at(x, y) };
    }

    function tensorHtml(ten) {
      const shape = `<span class="tx-shape">${shapeHtml(ten.shape)}</span><span class="tx-num">= ${shapeNum(ten.shape, D)}</span>`;
      let pic;
      if (ten.kind === "ids") {
        // 目标句子的 token 是中文，英文页上也照原样显示
        const lang = EN && ten.ctx === "tgt" ? ' lang="zh-CN"' : "";
        pic = `<span class="tx-tokens"${lang}>${ten.tokens.map((x, i) => `<span class="tx-tok${ten.ctx === "src" && i === ten.tokens.length - 1 ? " is-pad" : ""}">${esc(x)}</span>`).join("")}</span>`;
      } else {
        pic = glyphSvg(ten, D, false);
      }
      return `<div class="tx-tensor"><div class="tx-tpic">${pic}</div><div class="tx-tmeta"><div class="tx-tname">${esc(ten.name)}</div><div>${shape}</div></div></div>`;
    }

    function renderPanel() {
      const id = state.sel;
      const ctx = ctxOf(view, id || "");
      const inf = id ? info(id, ctx, D) : null;
      if (window.MathJax && MathJax.typesetClear) {
        MathJax.typesetClear([panel]);
      }
      if (!inf) {
        panel.innerHTML = t(
          `<div class="tx-empty"><p>选中一个模块，这里会显示：</p><ul><li>输入、输出张量的形状（记号和具体数字）</li><li>对应的公式</li><li>参考实现里的类名或代码</li><li>参数量和文章里的小节</li></ul></div>`,
          `<div class="tx-empty"><p>Select a module to see:</p><ul><li>the shapes of its input and output tensors (symbols and numbers)</li><li>its formula</li><li>the class or code in the reference implementation</li><li>its parameter count and the section in the post</li></ul></div>`
        );
        return;
      }
      const sec = SEC[inf.sec];
      const secHash = sec ? secId(inf.sec) : null;
      // 英文页上，和标题只差大小写的英文名不再重复显示
      const dup = EN && inf.en.toLowerCase() === inf.title.toLowerCase();
      let h = `<div class="tx-ptitle tx-k-${inf.kind}"><i></i><div><h4>${inf.title}</h4>${dup ? "" : `<div class="tx-en">${esc(inf.en)}</div>`}</div></div>`;
      h += `<p class="tx-desc">${inf.desc}</p>`;
      if (inf.ins.length) h += `<div class="tx-io"><div class="tx-io-label">${t("输入", "Input")}</div>${inf.ins.map(tensorHtml).join("")}</div>`;
      if (inf.outs.length) h += `<div class="tx-io"><div class="tx-io-label">${t("输出", "Output")}</div>${inf.outs.map(tensorHtml).join("")}</div>`;
      h += `<div class="tx-formula">\\[${inf.tex}\\]</div>`;
      h += `<dl class="tx-meta"><dt>${t("代码", "Code")}</dt><dd><code>${esc(inf.code)}</code></dd>`;
      if (inf.params) h += `<dt>${t("参数", "Params")}</dt><dd>${inf.params}</dd>`;
      h += `</dl><div class="tx-actions">`;
      if (inf.expand && view.id === "top") h += `<button type="button" class="viz-btn viz-btn--primary" data-expand="${inf.expand}">${t("展开内部 →", "Show inside →")}</button>`;
      if (secHash) h += `<a class="tx-link" href="#${esc(secHash)}">${t("读", "")}${esc(sec)} ↓</a>`;
      h += `</div>`;
      panel.innerHTML = h;
      typeset(panel);
    }

    function typeset(el) {
      const mj = window.MathJax;
      if (mj && mj.startup && mj.startup.promise && mj.typesetPromise) {
        mj.startup.promise.then(() => mj.typesetPromise([el])).catch(() => {});
      }
    }

    function renderChrome() {
      const total = STEPS.length;
      root.querySelector('[data-act="prev"]').disabled = state.step <= 0;
      root.querySelector('[data-act="next"]').disabled = state.step >= total - 1;
      bar.style.transform = `scaleX(${state.step < 0 ? 0 : (state.step + 1) / total})`;
      if (state.step >= 0) {
        narr.innerHTML = `<span class="tx-stepno">${state.step + 1} / ${total}</span>${STEPS[state.step][3]}`;
      } else {
        narr.innerHTML = INTRO;
      }
      if (view.id === "top") {
        crumb.innerHTML = `<span class="tx-crumb-here">${t("整体结构", "Overview")}</span><span class="tx-crumb-hint">${t("Encoder（左）· Decoder（右）", "Encoder (left) · Decoder (right)")}</span>`;
      } else {
        crumb.innerHTML = `<button type="button" class="tx-back" data-view="top">${t("← 整体结构", "← Overview")}</button><span class="tx-crumb-sep">›</span><span class="tx-crumb-here">${esc(view.title)}</span>`;
      }
      const sep = t("，", ", ");
      dimsEl.innerHTML = [`B = ${D.B}`, `S = ${D.S}`, `T = ${D.T}`, `d = ${D.d}`, `h = ${D.h}`, `d<sub>h</sub> = ${D.d_h}`, `d<sub>ff</sub> = ${D.d_ff}`, `|𝒱| = ${D.V}`].join(sep);
      playBtn.textContent = state.timer ? t("暂停", "Pause") : t("自动播放", "Autoplay");
      playBtn.classList.toggle("is-on", !!state.timer);
    }

    function setView(id, animate) {
      if (view.id === id) return;
      view = makeView(id);
      lastPacket = null;
      if (animate) {
        svg.classList.remove("is-enter");
        svg.getBoundingClientRect();
        svg.classList.add("is-enter");
      }
    }

    function render() {
      renderChrome();
      renderDiagram();
      renderPanel();
    }

    function goStep(i) {
      i = Math.max(0, Math.min(STEPS.length - 1, i));
      state.step = i;
      const st = STEPS[i];
      setView(st[0], true);
      state.sel = st[1];
      render();
    }

    function stopPlay() {
      if (state.timer) {
        clearInterval(state.timer);
        state.timer = null;
      }
    }

    function togglePlay() {
      if (state.timer) {
        stopPlay();
        renderChrome();
        return;
      }
      if (state.step >= STEPS.length - 1) state.step = -1;
      goStep(state.step + 1);
      state.timer = setInterval(() => {
        if (state.step >= STEPS.length - 1) {
          stopPlay();
          renderChrome();
          return;
        }
        goStep(state.step + 1);
      }, 2200);
      renderChrome();
    }

    root.addEventListener("click", (event) => {
      const t = event.target;
      const act = t.closest("[data-act]");
      if (act) {
        const a = act.dataset.act;
        if (a !== "play") stopPlay();
        if (a === "next") goStep(state.step + 1);
        else if (a === "prev") goStep(state.step - 1);
        else if (a === "play") togglePlay();
        else if (a === "reset") {
          state.step = -1;
          state.sel = null;
          setView("top", true);
          render();
        }
        return;
      }
      const ex = t.closest("[data-expand]");
      if (ex) {
        stopPlay();
        const parent = t.closest("[data-node]");
        if (parent) state.sel = parent.dataset.node;
        state.step = -1;
        setView(ex.dataset.expand, true);
        render();
        return;
      }
      const back = t.closest("[data-view]");
      if (back) {
        stopPlay();
        state.step = -1;
        setView(back.dataset.view, true);
        render();
        return;
      }
      const nd = t.closest("[data-node]");
      if (nd) {
        stopPlay();
        state.step = -1;
        state.sel = nd.dataset.node;
        render();
      }
    });

    root.addEventListener("keydown", (event) => {
      const nd = event.target.closest && event.target.closest("[data-node]");
      if (nd && (event.key === "Enter" || event.key === " ")) {
        event.preventDefault();
        stopPlay();
        state.step = -1;
        state.sel = nd.dataset.node;
        render();
        const again = svg.querySelector(`[data-node="${nd.dataset.node}"]`);
        if (again) again.focus();
      } else if (event.target.tagName !== "SELECT" && (event.key === "ArrowRight" || event.key === "ArrowLeft")) {
        if (!root.contains(document.activeElement)) return;
        event.preventDefault();
        stopPlay();
        goStep(state.step + (event.key === "ArrowRight" ? 1 : -1));
      }
    });

    root.addEventListener("change", (event) => {
      const p = event.target.dataset.param;
      if (!p) return;
      if (p === "numeric") state.numeric = event.target.checked;
      else state[p] = Number(event.target.value);
      D = makeDims(state.d, state.h);
      lastPacket = null;
      render();
    });

    render();
    // 跨过 viz.css 里放大标签字号的断点时重新适配
    if (EN && window.matchMedia) {
      const mq = window.matchMedia("(max-width: 560px)");
      if (mq.addEventListener) mq.addEventListener("change", fitLabels);
    }
  }

  window.NoteViz.define("transformer", init);
})();
