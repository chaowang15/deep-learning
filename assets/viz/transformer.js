/* Transformer 结构浏览器（transformer-study 第 4.1 节）。
   点选模块查看输入输出 shape、公式、代码和对应小节；带 + 的模块可以展开内部；
   “下一步”按数据流动的顺序走完一次前向：Encoder → Decoder → Generator。
   记号和代码名都以文章为准：B、S、T、d、h、d_h、d_ff、|V|，参考实现 [5] 的类名。 */
(function () {
  "use strict";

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
  const SEC = {
    "4.1": ["41-transformer-流程图", "4.1 节 Transformer 流程图"],
    "4.2.1": ["421-输入-embedding", "4.2.1 节 输入 Embedding"],
    "4.2.2": ["422-位置编码", "4.2.2 节 位置编码"],
    "4.4": ["44-缩放点积注意力单头", "4.4 节 缩放点积注意力"],
    "4.5": ["45-多头注意力", "4.5 节 多头注意力"],
    "4.6": ["46-encoder-中注意力之后的操作", "4.6 节 注意力之后的操作"],
    "4.7.3": ["473-encoderlayer-和-encoder", "4.7.3 节 EncoderLayer 和 Encoder"],
    "4.8.2": ["482-第一个多头注意力带-mask-的自注意力", "4.8.2 节 带 mask 的自注意力"],
    "4.8.3": ["483-交叉注意力", "4.8.3 节 交叉注意力"],
    "4.8.4": ["484-整个-decoder-的实现", "4.8.4 节 Decoder 的实现"],
    "4.9": ["49-完整的-transformer-实现", "4.9 节 完整的 Transformer"],
    "4.10.2": ["4102-最终的损失实现", "4.10.2 节 损失"],
    "4.11": ["411-推理", "4.11 节 推理"]
  };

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
          title: "源句子 token id", en: "src", kind: "io",
          desc: "英文源句子切成 token、查词表得到的整数 id。batch 里的句子补齐到同一长度，不足的位置补 pad（id 为 0）。这里 S = 7，最后一个是 pad。",
          ins: [], outs: [{ name: "src", shape: ["B", "S"], kind: "ids", ctx: "src", tokens: SRC }],
          tex: String.raw`\text{src}\in\{0,1,\dots,|\mathcal V|-1\}^{B\times S}`,
          code: "batch.src", sec: "4.2.1"
        };
      case "tgt_ids":
        return {
          title: "目标句子 token id（右移一位）", en: "tgt[:, :-1]", kind: "io",
          desc: "Decoder 的输入是目标句子去掉最后一个 token、以 &lt;bos&gt; 开头，每个位置要预测的是下一个 token（teacher forcing）。训练时整句一起送进去，靠 mask 挡住未来的位置。这里 T = 6。",
          ins: [], outs: [{ name: "tgt", shape: ["B", "T"], kind: "ids", ctx: "tgt", tokens: TGT }],
          tex: String.raw`\begin{aligned}\text{输入}&:\ \texttt{tgt[:, :-1]}\\\text{目标}&:\ \texttt{tgt[:, 1:]}\end{aligned}`,
          code: "batch.tgt，batch.tgt_y", sec: "4.10.2"
        };
      case "src_emb":
      case "tgt_emb":
        return {
          title: "Embedding ×√d", en: "Embeddings", kind: "embed",
          desc: `用一张 |𝒱|×d 的查找表把每个 id 变成 d 维向量，再乘以 √d（= ${Math.sqrt(D.d).toFixed(1)}），让它和位置编码的数值相当。${ctx === "dec" ? "Decoder 用目标语言的词表。" : ""}`,
          ins: [{ name: ctx === "enc" ? "src" : "tgt", shape: ["B", L], kind: "ids", ctx: ctx === "enc" ? "src" : "tgt", tokens: ctx === "enc" ? SRC : TGT }],
          outs: [act("X", L)],
          tex: String.raw`X=\text{Embed}(\text{ids})\cdot\sqrt{d}`,
          code: "Embeddings.forward：self.lut(x) * math.sqrt(self.d_model)",
          params: `|𝒱|·d = ${fmtCount(D.V * D.d)}`, sec: "4.2.1"
        };
      case "src_pe":
      case "tgt_pe":
        return {
          title: "位置编码", en: "Positional Encoding", kind: "embed",
          desc: "加上只取决于位置的 sin / cos 编码，让模型分得出词序；之后有一个 dropout。结果就是第 1 层的输入。",
          ins: [act("X", L)], outs: [act("X + PE", L)],
          tex: String.raw`\begin{aligned}X&=X+PE_{[:${L}]}\\PE_{(pos,2i)}&=\sin\big(pos/10000^{2i/d}\big)\\PE_{(pos,2i+1)}&=\cos\big(pos/10000^{2i/d}\big)\end{aligned}`,
          code: "PositionalEncoding.forward",
          params: "0（pe 是 buffer，不训练）", sec: "4.2.2"
        };
      case "enc_layer":
        return {
          title: "EncoderLayer ×L", en: "Encoder", kind: "container",
          desc: `L = ${D.L} 个结构相同、参数不共享的层。每层两个子层：多头自注意力和前馈网络，各自后面跟一个 Add & Norm。输入输出形状相同。`,
          ins: [act("X", "S"), { name: "src_mask", shape: ["B", 1, "S"], kind: "mask", ctx: "enc" }],
          outs: [act("X", "S")],
          tex: String.raw`\begin{aligned}X&=\text{LayerNorm}(X+\text{MultiHead}(X))\\X&=\text{LayerNorm}(X+\text{FFN}(X))\end{aligned}`,
          code: "EncoderLayer、Encoder",
          params: `每层 ${fmtCount(4 * D.d * D.d + 4 * D.d + 2 * D.d * D.d_ff + D.d_ff + D.d + 4 * D.d)}（注意力 + FFN + 2 个 LayerNorm）`,
          sec: "4.7.3"
        };
      case "dec_layer":
        return {
          title: "DecoderLayer ×L", en: "Decoder", kind: "container",
          desc: `同样 L = ${D.L} 层。每层三个子层：带 mask 的自注意力、交叉注意力（K、V 来自 memory）、前馈网络，各自后面跟一个 Add & Norm。`,
          ins: [act("x", "T"), act("memory", "S"), { name: "src_mask", shape: ["B", 1, "S"], kind: "mask", ctx: "cross" }, { name: "tgt_mask", shape: ["B", "T", "T"], kind: "mask", ctx: "dec" }],
          outs: [act("x", "T")],
          tex: String.raw`\begin{aligned}x&=\text{LayerNorm}(x+\text{MaskedMHA}(x))\\x&=\text{LayerNorm}(x+\text{MHA}(x,\text{mem},\text{mem}))\\x&=\text{LayerNorm}(x+\text{FFN}(x))\end{aligned}`,
          code: "DecoderLayer、Decoder",
          params: `每层 ${fmtCount(2 * (4 * D.d * D.d + 4 * D.d) + 2 * D.d * D.d_ff + D.d_ff + D.d + 6 * D.d)}`,
          sec: "4.8.4"
        };
      case "enc_attn":
      case "dec_attn":
        return {
          title: ctx === "enc" ? "多头自注意力" : "带 mask 的多头自注意力",
          en: ctx === "enc" ? "Multi-Head Self-Attention" : "Masked Multi-Head Attention", kind: "attn",
          desc: ctx === "enc"
            ? "Q、K、V 都来自同一个 X。h 个头并行计算缩放点积注意力，再拼接、投影回 d 维。src_mask 只屏蔽 pad。"
            : "结构和 Encoder 的自注意力完全相同，区别是 tgt_mask：同时屏蔽 pad 和未来的位置，第 i 个 token 只能看到前 i 个 token。",
          ins: [act("X", L), { name: maskName, shape: maskShape, kind: "mask", ctx }],
          outs: [act("MultiHead(X)", L)],
          tex: String.raw`\begin{aligned}\text{MultiHead}(X)&=\text{Concat}(\text{head}_1,\dots,\text{head}_h)\,W^O\\\text{head}_i&=\text{softmax}\Big(\frac{Q_iK_i^\top}{\sqrt{d_h}}+M\Big)V_i\end{aligned}`,
          code: `MultiHeadedAttention.forward；在层里调用 self_attn(x, x, x, ${ctx === "enc" ? "mask" : "tgt_mask"})`,
          params: mhaParams, sec: ctx === "enc" ? "4.5" : "4.8.2", expand: `attn:${ctx}`
        };
      case "dec_cross":
        return {
          title: "交叉注意力", en: "Cross-Attention", kind: "attn",
          desc: "Q 来自 Decoder 上一个子层的输出（长度 T），K、V 来自 Encoder 的输出 memory（长度 S）。计算和自注意力完全相同，只是分数矩阵是 T×S；mask 用 src_mask 屏蔽源句子的 pad。",
          ins: [act("x → Q", "T"), act("memory → K, V", "S"), { name: "src_mask", shape: ["B", 1, "S"], kind: "mask", ctx: "cross" }],
          outs: [act("输出", "T")],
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
          title: "Add & Norm", en: "残差 + LayerNorm", kind: "norm",
          desc: "把子层的输入和输出相加（残差连接），再对每个 token 的 d 维向量做 LayerNorm。图里按原论文画成 Post-LN；参考实现是 Pre-LN：x + dropout(sublayer(norm(x)))，展开后可以看到对比。",
          ins: [act("X", L), act("Sublayer(X)", L)], outs: [act("LayerNorm(X + Sublayer(X))", L)],
          tex: String.raw`X=\text{LayerNorm}\big(X+\text{Sublayer}(X)\big)`,
          code: "SublayerConnection.forward",
          params: "2d = " + fmtCount(2 * D.d) + "（LayerNorm 的 γ、β）", sec: "4.6", expand: `addnorm:${ctx}`
        };
      case "enc_ffn":
      case "dec_ffn":
        return {
          title: "前馈网络 FFN", en: "Position-wise Feed-Forward", kind: "ffn",
          desc: "两个 Linear 中间一个 ReLU，中间层升到 d_ff = 4d 维。同一组参数作用在每个位置上，位置之间不交互。",
          ins: [act("X", L)], outs: [act("FFN(X)", L)],
          tex: String.raw`\text{FFN}(x)=\max(0,\,xW_1+b_1)\,W_2+b_2`,
          code: "PositionwiseFeedForward.forward：self.w_2(self.dropout(self.w_1(x).relu()))",
          params: ffnParams, sec: "4.6", expand: `ffn:${ctx}`
        };
      case "enc_norm":
        return {
          title: "最后的 LayerNorm → memory", en: "Encoder.norm", kind: "norm",
          desc: "参考实现是 Pre-LN，残差相加后的结果没有归一化，所以 L 层之后补一层 LayerNorm。输出叫 memory，Decoder 的每一层交叉注意力都用它来算 K、V。",
          ins: [act("X", "S")], outs: [act("memory", "S")],
          tex: String.raw`\text{memory}=\text{LayerNorm}(X)`,
          code: "Encoder.forward 末尾的 self.norm(x)", params: "2d = " + fmtCount(2 * D.d), sec: "4.7.3"
        };
      case "dec_norm":
        return {
          title: "最后的 LayerNorm", en: "Decoder.norm", kind: "norm",
          desc: "和 Encoder 一样，Pre-LN 需要在 L 层之后补一层 LayerNorm。",
          ins: [act("x", "T")], outs: [act("x", "T")],
          tex: String.raw`x=\text{LayerNorm}(x)`,
          code: "Decoder.forward 末尾的 self.norm(x)", params: "2d = " + fmtCount(2 * D.d), sec: "4.8.4"
        };
      case "gen_proj":
        return {
          title: "Linear：投影到词表", en: "Generator.proj", kind: "gen",
          desc: "把每个位置的 d 维向量投影成 |𝒱| 个 logits（目标语言词表的大小，这里取 10000）。",
          ins: [act("x", "T")], outs: [{ name: "logits", shape: ["B", "T", "V"], kind: "probs" }],
          tex: String.raw`\text{logits}=x\,W_{\text{proj}}+b`,
          code: "Generator：self.proj = nn.Linear(d_model, vocab)",
          params: `d·|𝒱| + |𝒱| = ${fmtCount(D.d * D.V + D.V)}`, sec: "4.9"
        };
      case "gen_softmax":
        return {
          title: "log_softmax", en: "Generator", kind: "softmax",
          desc: "在词表维上做 log_softmax，得到每个位置在整个词表上的 log 概率。训练时它和 label smoothing 后的目标分布算 KL 散度（4.10 节）。",
          ins: [{ name: "logits", shape: ["B", "T", "V"], kind: "probs" }],
          outs: [{ name: "log 概率", shape: ["B", "T", "V"], kind: "probs" }],
          tex: String.raw`\begin{aligned}&\log p(y_{t+1}\mid y_{\le t},\text{src})\\&\quad=\log\text{softmax}(\text{logits})\end{aligned}`,
          code: "F.log_softmax(self.proj(x), dim=-1)", params: "0", sec: "4.9"
        };
      case "out":
        return {
          title: "输出：下一个 token 的分布", en: "prediction", kind: "io",
          desc: `位置 i 的分布预测第 i + 1 个 token：训练时和 tgt[:, 1:]（${NEXT.join(" ")}）比较算损失，一次前向得到所有位置的损失；推理时只取最后一个位置 out[:, -1]，选出的 token 拼到输入后面再算下一步。`,
          ins: [{ name: "log 概率", shape: ["B", "T", "V"], kind: "probs" }],
          outs: [{ name: "目标 tgt[:, 1:]", shape: ["B", "T"], kind: "ids", ctx: "tgt", tokens: NEXT }],
          tex: String.raw`\begin{aligned}\text{训练}&:\ \mathcal L=\textstyle\sum_t \mathrm{KL}\big(y'_t\,\Vert\,p_t\big)\\\text{推理}&:\ \hat y=\arg\max\, p_{\text{last}}\end{aligned}`,
          code: "SimpleLossCompute、evaluate", sec: "4.11"
        };

      // ----- 注意力内部（ctx = enc / dec / cross） -----
      case "in_x":
        return ctx === "cross"
          ? { title: "x：Decoder 一侧", en: "query 的来源", kind: "io", desc: "Decoder 上一个子层（带 mask 的自注意力 + Add & Norm）的输出，只用来算 Q。", ins: [], outs: [act("x", "T")], tex: String.raw`x\in\mathbb R^{B\times T\times d}`, code: "src_attn(x, memory, memory, src_mask) 的第一个参数", sec: "4.8.3" }
          : { title: "X：子层的输入", en: "query = key = value", kind: "io", desc: `自注意力里 Q、K、V 来自同一个张量：${side} 上一层的输出（第 1 层是 embedding 加位置编码）。`, ins: [], outs: [act("X", L)], tex: String.raw`X\in\mathbb R^{B\times ${L}\times d}`, code: `self_attn(x, x, x, ${ctx === "enc" ? "mask" : "tgt_mask"})`, sec: "4.4" };
      case "in_mem":
        return { title: "memory：Encoder 的输出", en: "key、value 的来源", kind: "io", desc: "Encoder 最后一层 LayerNorm 的输出。每一层 Decoder 的交叉注意力都用同一个 memory，Encoder 只算一次。", ins: [], outs: [act("memory", "S")], tex: String.raw`\text{memory}\in\mathbb R^{B\times S\times d}`, code: "Transformer.encode(src, src_mask)", sec: "4.8.3" };
      case "q_proj":
      case "k_proj":
      case "v_proj": {
        const which = id[0].toUpperCase();
        const len = which === "Q" ? L : Lk;
        const from = ctx === "cross" ? (which === "Q" ? "x" : "memory") : "X";
        const idx = { Q: 0, K: 1, V: 2 }[which];
        return {
          title: `Linear：算出 ${which}`, en: `${which.toLowerCase()} 投影`, kind: "linear",
          desc: `一个 d×d 的 Linear。实现里把 h 个头各自的 d×d<sub>h</sub> 投影矩阵并排拼成一个 d×d，一次算出所有头的 ${which}。${ctx === "cross" ? (which === "Q" ? "交叉注意力中 Q 来自 Decoder 一侧。" : "交叉注意力中 K、V 来自 memory，长度是 S。") : ""}`,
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
          title: `分头：${which}`, en: "view + transpose", kind: "op",
          desc: `把最后一维 d 拆成 h 个头、每个头 d<sub>h</sub> = d/h = ${D.d_h} 维，再交换第 1、2 维，让头成为和 B 一样的“batch”维。只改形状，没有计算。`,
          ins: [act(which, len)],
          outs: [{ name: `${which}（多头）`, shape: ["B", "h", len, "d_h"], kind: "heads" }],
          tex: String.raw`(B,${len},d)\to(B,${len},h,d_h)\to(B,h,${len},d_h)`,
          code: ".view(batch_size, -1, self.h, self.d_k).transpose(1, 2)", params: "0", sec: "4.5"
        };
      }
      case "qk":
        return {
          title: "Q 乘 Kᵀ：打分", en: "MatMul", kind: "attn",
          desc: `每个头里，第 i 个 query 和第 j 个 key 的点积就是分数矩阵的 (i, j) 元素。matmul 只对最后两维做矩阵乘，B、h 当作 batch。${ctx === "cross" ? "交叉注意力里分数矩阵是 T×S。" : ""}`,
          ins: [{ name: "Q", shape: ["B", "h", L, "d_h"], kind: "heads" }, { name: "K", shape: ["B", "h", Lk, "d_h"], kind: "heads" }],
          outs: [{ name: "Scores", shape: ["B", "h", L, Lk], kind: "scores", ctx }],
          tex: String.raw`\text{Scores}=QK^\top`,
          code: "torch.matmul(query, key.transpose(-2, -1))", params: "0", sec: "4.4"
        };
      case "scale":
        return {
          title: "缩放 ÷√dₕ", en: "Scale", kind: "attn",
          desc: `除以 √d<sub>h</sub> = ${Math.sqrt(D.d_h).toFixed(D.d_h === 64 || D.d_h === 16 || D.d_h === 256 ? 0 : 2)}。q、k 各维独立、方差为 1 时，点积的方差是 d<sub>h</sub>；缩放把它拉回 1，避免 softmax 过尖、梯度过小。`,
          ins: [{ name: "Scores", shape: ["B", "h", L, Lk], kind: "scores", ctx }],
          outs: [{ name: "Scores / √dₕ", shape: ["B", "h", L, Lk], kind: "scores", ctx }],
          tex: String.raw`\text{Scores}=\frac{QK^\top}{\sqrt{d_h}}`,
          code: "/ math.sqrt(d_k)", params: "0", sec: "4.4"
        };
      case "mask":
      case "mask_in":
        return {
          title: `mask：${maskName}`, en: "masked_fill", kind: "mask",
          desc: ctx === "dec"
            ? "look-ahead mask 和 pad mask 做“且”：对角线以上（key 在 query 之后）的位置被屏蔽，填成 −1e9，softmax 后权重为 0。"
            : "屏蔽源句子里 pad 所在的列（图中最后一列）：任何 query 都不应该关注 pad。被屏蔽的位置填 −1e9（相当于 −∞），不填 0 是因为 e⁰ = 1 仍会分到权重。",
          ins: [{ name: "Scores", shape: ["B", "h", L, Lk], kind: "scores", ctx }, { name: `${maskName}（unsqueeze(1) 后）`, shape: ctx === "dec" ? ["B", 1, "T", "T"] : ["B", 1, 1, "S"], kind: "mask", ctx }],
          outs: [{ name: "Scores + M", shape: ["B", "h", L, Lk], kind: "masked", ctx }],
          tex: String.raw`\text{Scores}+M,\qquad M_{ij}=\begin{cases}0 & \text{允许}\\-\infty & \text{屏蔽}\end{cases}`,
          code: ctx === "dec" ? "scores.masked_fill(mask == 0, -1e9)；mask 来自 make_std_mask" : "scores.masked_fill(mask == 0, -1e9)；src_mask = (src != pad).unsqueeze(-2)",
          params: "0", sec: ctx === "dec" ? "4.8.2" : "4.4"
        };
      case "softmax":
        return {
          title: "softmax：得到注意力权重 A", en: "Softmax", kind: "softmax",
          desc: `在最后一维（key 所在的维）上归一化：每一行非负、和为 1。${ctx === "dec" ? "屏蔽之后 A 是下三角的。" : "pad 列的权重为 0。"}格子的深浅是示意数值。`,
          ins: [{ name: "Scores + M", shape: ["B", "h", L, Lk], kind: "masked", ctx }],
          outs: [{ name: "A", shape: ["B", "h", L, Lk], kind: "attn", ctx }],
          tex: String.raw`A=\text{softmax}(\text{Scores}+M),\qquad \textstyle\sum_j A_{ij}=1`,
          code: "p_attn = scores.softmax(dim=-1)", params: "0", sec: "4.4"
        };
      case "av":
        return {
          title: "A 乘 V：加权平均", en: "MatMul", kind: "attn",
          desc: "输出的第 i 行是 V 的各行按 A 第 i 行的权重做的加权平均。A 在前、V 在后。",
          ins: [{ name: "A", shape: ["B", "h", L, Lk], kind: "attn", ctx }, { name: "V", shape: ["B", "h", Lk, "d_h"], kind: "heads" }],
          outs: [{ name: "head₁ … headₕ", shape: ["B", "h", L, "d_h"], kind: "heads" }],
          tex: String.raw`\text{head}_i=A_iV_i`,
          code: "torch.matmul(p_attn, value)", params: "0", sec: "4.4"
        };
      case "concat":
        return {
          title: "拼接所有头", en: "Concat", kind: "op",
          desc: "把头的维度换回去，再把 h 个 d<sub>h</sub> 维拼成 d 维。transpose 之后内存不连续，view 之前要 contiguous()。",
          ins: [{ name: "head₁ … headₕ", shape: ["B", "h", L, "d_h"], kind: "heads" }],
          outs: [act("Concat", L)],
          tex: String.raw`(B,h,${L},d_h)\to(B,${L},h,d_h)\to(B,${L},d)`,
          code: "x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)", params: "0", sec: "4.5"
        };
      case "o_proj":
        return {
          title: "输出投影 W<sup>O</sup>", en: "Linear", kind: "linear",
          desc: "一个 d×d 的 Linear，把各个头的信息混合起来；输出和注意力的输入形状相同，才能做残差相加。",
          ins: [act("Concat", L)], outs: [act("MultiHead", L)],
          tex: String.raw`\begin{aligned}&\text{Concat}(\text{head}_1,\dots,\text{head}_h)\,W^O\\&W^O\in\mathbb R^{d\times d}\end{aligned}`,
          code: "self.linears[-1](x)", params: `d² + d = ${fmtCount(D.d * D.d + D.d)}`, sec: "4.5"
        };
      case "a_out":
        return { title: "注意力的输出", en: "output", kind: "io", desc: "形状和输入 X 相同，接下来进入 Add & Norm。", ins: [], outs: [act("MultiHead", L)], tex: String.raw`\in\mathbb R^{B\times ${L}\times d}`, code: "MultiHeadedAttention.forward 的返回值", sec: "4.5" };

      // ----- FFN 内部 -----
      case "f_in":
        return { title: "FFN 的输入", en: "x", kind: "io", desc: "上一个 Add & Norm 的输出，每个 token 一个 d 维向量。", ins: [], outs: [act("x", L)], tex: String.raw`x\in\mathbb R^{B\times ${L}\times d}`, code: "PositionwiseFeedForward.forward(x)", sec: "4.6" };
      case "w1":
        return { title: "Linear W₁：升维", en: "w_1", kind: "linear", desc: `把每个 token 从 d = ${D.d} 维升到 d<sub>ff</sub> = 4d = ${D.d_ff} 维，给逐位置的非线性变换更大的容量。`, ins: [act("x", L)], outs: [{ name: "xW₁ + b₁", shape: ["B", L, "d_ff"], kind: "wide" }], tex: String.raw`xW_1+b_1,\qquad W_1\in\mathbb R^{d\times d_{ff}}`, code: "self.w_1 = nn.Linear(d_model, d_ff)", params: `d·d<sub>ff</sub> + d<sub>ff</sub> = ${fmtCount(D.d * D.d_ff + D.d_ff)}`, sec: "4.6" };
      case "relu":
        return { title: "ReLU（+ dropout）", en: "relu", kind: "op", desc: "逐元素 max(0, ·)。参考实现在 ReLU 之后还有一个 dropout，图里省略。", ins: [{ name: "xW₁ + b₁", shape: ["B", L, "d_ff"], kind: "wide" }], outs: [{ name: "max(0, ·)", shape: ["B", L, "d_ff"], kind: "wide" }], tex: String.raw`\max(0,\,xW_1+b_1)`, code: "self.w_1(x).relu()，self.dropout(...)", params: "0", sec: "4.6" };
      case "w2":
        return { title: "Linear W₂：降回 d 维", en: "w_2", kind: "linear", desc: "降回 d 维，FFN 的输出和输入形状相同，可以做残差相加。", ins: [{ name: "max(0, ·)", shape: ["B", L, "d_ff"], kind: "wide" }], outs: [act("FFN(x)", L)], tex: String.raw`\begin{aligned}&\max(0,\,xW_1+b_1)\,W_2+b_2\\&W_2\in\mathbb R^{d_{ff}\times d}\end{aligned}`, code: "self.w_2 = nn.Linear(d_ff, d_model)", params: `d<sub>ff</sub>·d + d = ${fmtCount(D.d_ff * D.d + D.d)}`, sec: "4.6" };
      case "f_out":
        return { title: "FFN 的输出", en: "output", kind: "io", desc: "接下来进入 Add & Norm。", ins: [], outs: [act("FFN(x)", L)], tex: String.raw`\in\mathbb R^{B\times ${L}\times d}`, code: "PositionwiseFeedForward.forward 的返回值", sec: "4.6" };

      // ----- Add & Norm 内部 -----
      case "n_res":
        return { title: "残差：子层的输入 X", en: "residual", kind: "io", desc: "子层的输入不经过任何变换，直接送到加号（残差连接）。", ins: [], outs: [act("X", L)], tex: "X", code: "SublayerConnection.forward 的参数 x", sec: "4.6" };
      case "n_sub":
        return { title: "子层的输出", en: "Sublayer(X)", kind: "io", desc: "多头注意力或 FFN 的输出，形状和 X 相同。参考实现在相加之前还有一个 dropout。", ins: [], outs: [act("Sublayer(X)", L)], tex: String.raw`\text{Sublayer}(X)`, code: "self.dropout(sublayer(...))", sec: "4.6" };
      case "add":
        return { title: "残差相加", en: "Add", kind: "op", desc: "逐元素相加。梯度可以沿这条“捷径”直接传回前面的层。", ins: [act("X", L), act("Sublayer(X)", L)], outs: [act("X + Sublayer(X)", L)], tex: String.raw`X+\text{Sublayer}(X)`, code: "x + self.dropout(sublayer(self.norm(x)))", params: "0", sec: "4.6" };
      case "ln":
        return { title: "LayerNorm", en: "Norm", kind: "norm", desc: "对每个 token 的 d 维向量单独减均值、除以标准差，再乘 γ 加 β。统计量不依赖 batch，训练和推理一致（四种归一化的对比见<a href='/deep-learning/nn-basics/#101-四种归一化'>神经网络基础第 10.1 节</a>的交互图）。", ins: [act("X + Sublayer(X)", L)], outs: [act("输出", L)], tex: String.raw`\begin{aligned}&\text{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta\\&\mu,\sigma^2\ \text{在每个 token 的 } d \text{ 维上统计}\end{aligned}`, code: "LayerNorm（参考实现自己写的类，作用同 nn.LayerNorm(d)）", params: "2d = " + fmtCount(2 * D.d), sec: "4.6" };
      case "n_out":
        return { title: "Add & Norm 的输出", en: "output", kind: "io", desc: "送进下一个子层或下一层。", ins: [], outs: [act("输出", L)], tex: String.raw`\in\mathbb R^{B\times ${L}\times d}`, code: "SublayerConnection.forward 的返回值", sec: "4.6" };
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
    put("src_ids", E, 14, "源句子 src", "io", { tokens: "src" });
    put("src_emb", E, 64, "Embedding ×√d", "embed");
    put("src_pe", E, 112, "+ 位置编码", "embed");
    put("enc_attn", E, 174, "多头自注意力", "attn", { expand: "attn:enc" });
    put("enc_an1", E, 222, "Add & Norm", "norm", { expand: "addnorm:enc" });
    put("enc_ffn", E, 270, "前馈网络 FFN", "ffn", { expand: "ffn:enc" });
    put("enc_an2", E, 318, "Add & Norm", "norm", { expand: "addnorm:enc" });
    put("enc_norm", E, 386, "LayerNorm → memory", "norm");
    put("tgt_ids", Dx, 14, "目标句子 tgt", "io", { tokens: "tgt" });
    put("tgt_emb", Dx, 64, "Embedding ×√d", "embed");
    put("tgt_pe", Dx, 112, "+ 位置编码", "embed");
    put("dec_attn", Dx, 174, "带 mask 的自注意力", "attn", { expand: "attn:dec" });
    put("dec_an1", Dx, 222, "Add & Norm", "norm", { expand: "addnorm:dec" });
    put("dec_cross", Dx, 270, "交叉注意力", "attn", { expand: "attn:cross" });
    put("dec_an2", Dx, 318, "Add & Norm", "norm", { expand: "addnorm:dec" });
    put("dec_ffn", Dx, 366, "前馈网络 FFN", "ffn", { expand: "ffn:dec" });
    put("dec_an3", Dx, 414, "Add & Norm", "norm", { expand: "addnorm:dec" });
    put("dec_norm", Dx, 482, "LayerNorm", "norm");
    put("gen_proj", Dx, 530, "Linear → 词表", "gen");
    put("gen_softmax", Dx, 578, "log_softmax", "softmax");
    n.out = node("out", Dx, 628, BW, 36, "预测下一个 token", "io", { tokens: "out" });
    const containers = [
      node("enc_layer", E - 18, 152, BW + 36, 216, "Encoder 层", "container", { rep: "×L", side: "enc" }),
      node("dec_layer", Dx - 18, 152, BW + 36, 312, "Decoder 层", "container", { rep: "×L", side: "dec" })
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
      n.in_x = node("in_x", 40, 24, 120, 34, "x（Decoder）", "io");
      n.in_mem = node("in_mem", 175, 24, 255, 34, "memory（Encoder 输出）", "io");
    } else {
      n.in_x = node("in_x", 135, 24, 200, 34, ctx === "enc" ? "X（Encoder 子层输入）" : "X（Decoder 子层输入）", "io");
    }
    n.q_proj = node("q_proj", cq - w / 2, 96, w, BH, "Linear → Q", "linear");
    n.k_proj = node("k_proj", ck - w / 2, 96, w, BH, "Linear → K", "linear");
    n.v_proj = node("v_proj", cv - w / 2, 96, w, BH, "Linear → V", "linear");
    n.q_split = node("q_split", cq - w / 2, 156, w, BH, "分头", "op");
    n.k_split = node("k_split", ck - w / 2, 156, w, BH, "分头", "op");
    n.v_split = node("v_split", cv - w / 2, 156, w, BH, "分头", "op");
    n.qk = node("qk", 40, 224, 210, BH, "Q · Kᵀ", "attn");
    n.scale = node("scale", 40, 276, 210, BH, "÷ √dₕ", "attn");
    n.mask = node("mask", 40, 328, 210, BH, "Mask", "mask");
    n.mask_in = node("mask_in", 262, 328, 88, BH, ctx === "dec" ? "tgt_mask" : "src_mask", "mask", { small: true });
    n.softmax = node("softmax", 40, 380, 210, BH, "softmax", "softmax");
    n.av = node("av", 40, 442, 390, BH, "A · V", "attn");
    n.concat = node("concat", 135, 518, 200, BH, "拼接 Concat", "op");
    n.o_proj = node("o_proj", 135, 572, 200, BH, "输出投影 Linear", "linear");
    n.a_out = node("a_out", 135, 628, 200, 34, "输出", "io");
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
      `<text class="tx-heads-label" x="40" y="492">每个头单独计算，h 个头并行（×h）</text>`;
    const title = { enc: "Encoder 的多头自注意力", dec: "Decoder 带 mask 的多头自注意力", cross: "Decoder 的交叉注意力" }[ctx];
    return { id: `attn:${ctx}`, ctx, nodes: n, containers: [], edges, deco, title };
  }

  function ffnView(ctx) {
    const L = seqOf(ctx);
    const n = {};
    const x = 60;
    const w = 210;
    n.f_in = node("f_in", x, 96, w, 34, "x", "io");
    n.w1 = node("w1", x, 196, w, BH, "Linear W₁：升到 4d 维", "linear");
    n.relu = node("relu", x, 296, w, BH, "ReLU", "op");
    n.w2 = node("w2", x, 396, w, BH, "Linear W₂：降回 d 维", "linear");
    n.f_out = node("f_out", x, 496, w, 34, "FFN(x)", "io");
    const edges = [
      vEdge(n.f_in, n.w1, ["B", L, "d"], { glyph: { shape: ["B", L, "d"], kind: "act" } }),
      vEdge(n.w1, n.relu, ["B", L, "d_ff"], { glyph: { shape: ["B", L, "d_ff"], kind: "wide" } }),
      vEdge(n.relu, n.w2, ["B", L, "d_ff"], { glyph: { shape: ["B", L, "d_ff"], kind: "wide" } }),
      vEdge(n.w2, n.f_out, ["B", L, "d"], { glyph: { shape: ["B", L, "d"], kind: "act" } })
    ];
    const deco =
      `<text class="tx-note tx-note-strong" x="318" y="78">张量的形状</text>` +
      `<text class="tx-note" x="318" y="96">行 = token，宽 ∝ √维数</text>` +
      `<text class="tx-note" x="${VW / 2}" y="590" text-anchor="middle">每个位置（每一行）独立经过同一个 FFN，位置之间不交互</text>`;
    return { id: `ffn:${ctx}`, ctx, nodes: n, containers: [], edges, deco, title: ctx === "enc" ? "Encoder 的前馈网络" : "Decoder 的前馈网络", glyphs: 318 };
  }

  function addnormView(ctx) {
    const L = seqOf(ctx);
    const n = {};
    n.n_res = node("n_res", 40, 120, 160, 34, "X（残差）", "io");
    n.n_sub = node("n_sub", 270, 120, 160, 34, "Sublayer(X)", "io");
    n.add = node("add", 215, 236, 40, 40, "+", "op", { circle: true });
    n.ln = node("ln", 135, 330, 200, BH, "LayerNorm", "norm");
    n.n_out = node("n_out", 135, 424, 200, 34, "输出", "io");
    const S = ["B", L, "d"];
    const edges = [
      { from: "n_res", to: "add", shape: S, path: `M120,154V256H215`, lx: 126, ly: 206 },
      { from: "n_sub", to: "add", shape: S, path: `M350,154V256H255`, lx: 356, ly: 206 },
      { from: "add", to: "ln", shape: S, path: `M235,276V330`, lx: 241, ly: 322 },
      vEdge(n.ln, n.n_out, S)
    ];
    const deco =
      `<rect class="tx-callout" x="40" y="500" width="390" height="112" rx="10"/>` +
      `<text class="tx-note" x="56" y="526"><tspan class="tx-note-strong">图里是原论文的 Post-LN：</tspan></text>` +
      `<text class="tx-note tx-mono" x="56" y="546">X = LayerNorm(X + Sublayer(X))</text>` +
      `<text class="tx-note" x="56" y="574"><tspan class="tx-note-strong">参考实现是 Pre-LN（训练更稳）：</tspan></text>` +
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
    ["top", "src_ids", null, "源句子切成 S = 7 个 token（最后一个是补齐用的 pad），每个 token 是词表里的一个整数 id。"],
    ["top", "src_emb", null, "查表把每个 id 变成一个 d 维向量，再乘以 √d。"],
    ["top", "src_pe", null, "加上位置编码，形状不变。这就是第 1 个 Encoder 层的输入 X。"],
    ["top", "enc_attn", null, "Encoder 第 1 层的第一个子层：多头自注意力。下一步展开它的内部。"],
    ["attn:enc", "q_proj", ["q_proj", "k_proj", "v_proj"], "X 分三路，分别经过 W<sup>Q</sup>、W<sup>K</sup>、W<sup>V</sup> 三个 d×d 的 Linear，得到 Q、K、V。"],
    ["attn:enc", "q_split", ["q_split", "k_split", "v_split"], "把最后一维 d 拆成 h 个头、每个头 d<sub>h</sub> 维，再把头的维度换到前面：(B, S, d) → (B, h, S, d<sub>h</sub>)。"],
    ["attn:enc", "qk", null, "每个头里 Q 乘 K<sup>⊤</sup>，得到 S×S 的分数：第 i 行是第 i 个 token 对所有 token 的打分。"],
    ["attn:enc", "scale", null, "除以 √d<sub>h</sub>，把点积的方差拉回 1，避免 softmax 过尖。"],
    ["attn:enc", "mask", ["mask", "mask_in"], "src_mask 屏蔽 pad 所在的列（最后一列），这些位置填成 −1e9。"],
    ["attn:enc", "softmax", null, "对每一行做 softmax：每行和为 1，pad 列的权重变成 0。"],
    ["attn:enc", "av", null, "注意力权重 A 乘 V：每个 token 的输出是所有 V 行的加权平均。"],
    ["attn:enc", "concat", null, "把 h 个头的结果拼回来：(B, h, S, d<sub>h</sub>) → (B, S, d)。"],
    ["attn:enc", "o_proj", null, "最后经过输出投影 W<sup>O</sup>，多头自注意力的输出和输入形状相同。"],
    ["top", "enc_an1", null, "残差相加，再做 LayerNorm。"],
    ["ffn:enc", "w1", null, "前馈网络的第一个 Linear 把每个 token 从 d 维升到 d<sub>ff</sub> = 4d 维。"],
    ["ffn:enc", "relu", null, "ReLU 逐元素做非线性。"],
    ["ffn:enc", "w2", null, "第二个 Linear 降回 d 维。每个位置独立计算，位置之间不交互。"],
    ["top", "enc_an2", null, "再一次残差相加和 LayerNorm，第 1 个 Encoder 层结束，输出仍是 (B, S, d)。"],
    ["top", "enc_layer", null, "同样结构的层再重复 L − 1 次（参数不共享），形状始终不变。"],
    ["top", "enc_norm", null, "最后补一层 LayerNorm，输出就是 memory，交给 Decoder 的每一层。"],
    ["top", "tgt_ids", null, "Decoder 的输入是右移一位的目标句子：以 &lt;bos&gt; 开头，T = 6。训练时整句一起送进去（teacher forcing）。"],
    ["top", "tgt_emb", null, "目标语言的 Embedding，同样乘以 √d。"],
    ["top", "tgt_pe", null, "加上位置编码，得到 Decoder 第 1 层的输入。"],
    ["top", "dec_attn", null, "Decoder 第 1 层的第一个子层：带 mask 的多头自注意力，结构和 Encoder 的一样，区别在 mask。"],
    ["attn:dec", "q_proj", ["q_proj", "k_proj", "v_proj", "q_split", "k_split", "v_split"], "投影和分头与 Encoder 相同，只是长度换成 T。"],
    ["attn:dec", "qk", ["qk", "scale"], "打分并缩放，分数矩阵是 T×T。"],
    ["attn:dec", "mask", ["mask", "mask_in"], "tgt_mask 屏蔽对角线以上的位置：第 i 个 token 只能看到自己和之前的 token（look-ahead mask）。"],
    ["attn:dec", "softmax", null, "softmax 之后每一行只在自己和之前的位置上有权重，A 是下三角的。"],
    ["attn:dec", "o_proj", ["av", "concat", "o_proj"], "乘 V、拼接、输出投影都和 Encoder 相同，输出 (B, T, d)。"],
    ["top", "dec_an1", null, "残差相加和 LayerNorm。"],
    ["top", "dec_cross", null, "第二个子层是交叉注意力：Q 来自 Decoder，K、V 来自 Encoder 的输出 memory。"],
    ["attn:cross", "q_proj", ["in_x", "q_proj"], "Q 由 Decoder 一侧的 x 投影得到，长度是 T。"],
    ["attn:cross", "k_proj", ["in_mem", "k_proj", "v_proj"], "K、V 由 memory 投影得到，长度是源句子的 S。每一层 Decoder 用的都是同一个 memory。"],
    ["attn:cross", "qk", ["q_split", "k_split", "qk", "scale"], "分头、打分、缩放，分数矩阵是 T×S：每个目标位置对每个源 token 打分。"],
    ["attn:cross", "mask", ["mask", "mask_in"], "交叉注意力用 src_mask，屏蔽源句子的 pad 列。"],
    ["attn:cross", "softmax", null, "每个目标 token 在源句子上的注意力分布（示意数值：对角线附近较大，类似词对齐）。"],
    ["attn:cross", "o_proj", ["av", "concat", "o_proj"], "乘 V、拼接、输出投影，输出回到 (B, T, d)。"],
    ["top", "dec_an2", null, "残差相加和 LayerNorm。"],
    ["top", "dec_ffn", null, "前馈网络，和 Encoder 中的结构相同。"],
    ["top", "dec_an3", null, "残差相加和 LayerNorm，第 1 个 Decoder 层结束。"],
    ["top", "dec_layer", null, "Decoder 层同样重复 L 次，每层的交叉注意力都读同一个 memory。"],
    ["top", "dec_norm", null, "最后补一层 LayerNorm。"],
    ["top", "gen_proj", null, "Generator 的 Linear 把 d 维投影到词表大小 |𝒱|。"],
    ["top", "gen_softmax", null, "log_softmax 得到每个位置在整个词表上的 log 概率。"],
    ["top", "out", null, "位置 i 的分布预测第 i + 1 个 token：训练时和 tgt[:, 1:] 比较算损失；推理时只取最后一个位置。前向走完了。"]
  ];

  const INTRO = "点击任意模块查看输入输出的形状、公式和代码；带 <b>+</b> 的模块可以展开内部。也可以点「下一步」，按数据流动的顺序走完一次前向。";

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
        <div class="tx-steps" role="group" aria-label="逐步前向">
          <button type="button" class="viz-btn" data-act="prev" aria-label="上一步">◀ 上一步</button>
          <button type="button" class="viz-btn viz-btn--primary" data-act="next" aria-label="下一步">下一步 ▶</button>
          <button type="button" class="viz-btn" data-act="play" aria-label="自动播放">自动播放</button>
          <button type="button" class="viz-btn viz-btn--ghost" data-act="reset" aria-label="重置">重置</button>
        </div>
        <div class="tx-params">
          <label>d <select data-param="d"><option>256</option><option selected>512</option><option>1024</option></select></label>
          <label>h <select data-param="h"><option>4</option><option selected>8</option><option>16</option></select></label>
          <label class="tx-check"><input type="checkbox" data-param="numeric"> 显示数字</label>
        </div>
      </div>
      <div class="tx-progress" aria-hidden="true"><span></span></div>
      <div class="tx-narr" aria-live="polite"></div>
      <div class="tx-body">
        <div class="tx-diagram">
          <div class="tx-crumb"></div>
          <svg class="tx-svg" viewBox="0 0 ${VW} ${VH}" role="group" aria-label="Transformer 结构图"></svg>
        </div>
        <div class="tx-panel"></div>
      </div>
      <div class="tx-legend">
        <span class="tx-k-embed"><i></i>Embedding / 位置编码</span>
        <span class="tx-k-attn"><i></i>注意力</span>
        <span class="tx-k-linear"><i></i>Linear（有参数）</span>
        <span class="tx-k-norm"><i></i>Add &amp; Norm</span>
        <span class="tx-k-op"><i></i>只改形状 / 逐元素</span>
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
          `<text class="tx-container-rep" x="${c.x + c.w - 12}" y="${c.y + c.h - 9}" text-anchor="end">×L（L = ${D.L}）</text></g>`;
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
                s += `<rect class="g-cell ${n.tokens === "src" && i === toks.length - 1 ? "g-pad" : "g-id"}" x="${x0 + i * cw}" y="${n.y + n.h / 2 - 3.5}" width="${cw}" height="7"><title>${esc(t)}</title></rect>`;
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
            s += `<g class="tx-expand" data-expand="${n.expand}" role="button" aria-label="展开${esc(n.label)}的内部"><circle cx="${ex}" cy="${ey}" r="8.5"/><path d="M${ex - 4},${ey}H${ex + 4}M${ex},${ey - 4}V${ey + 4}"/></g>`;
          }
        }
        s += `</g>`;
      });
      s += `<g class="tx-packet" aria-hidden="true"></g>`;
      svg.innerHTML = s;
      placePacket();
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

    function tensorHtml(t) {
      const shape = `<span class="tx-shape">${shapeHtml(t.shape)}</span><span class="tx-num">= ${shapeNum(t.shape, D)}</span>`;
      let pic;
      if (t.kind === "ids") {
        pic = `<span class="tx-tokens">${t.tokens.map((x, i) => `<span class="tx-tok${t.ctx === "src" && i === t.tokens.length - 1 ? " is-pad" : ""}">${esc(x)}</span>`).join("")}</span>`;
      } else {
        pic = glyphSvg(t, D, false);
      }
      return `<div class="tx-tensor"><div class="tx-tpic">${pic}</div><div class="tx-tmeta"><div class="tx-tname">${esc(t.name)}</div><div>${shape}</div></div></div>`;
    }

    function renderPanel() {
      const id = state.sel;
      const ctx = ctxOf(view, id || "");
      const inf = id ? info(id, ctx, D) : null;
      if (window.MathJax && MathJax.typesetClear) {
        MathJax.typesetClear([panel]);
      }
      if (!inf) {
        panel.innerHTML = `<div class="tx-empty"><p>选中一个模块，这里会显示：</p><ul><li>输入、输出张量的形状（记号和具体数字）</li><li>对应的公式</li><li>参考实现里的类名或代码</li><li>参数量和文章里的小节</li></ul></div>`;
        return;
      }
      const sec = SEC[inf.sec];
      let h = `<div class="tx-ptitle tx-k-${inf.kind}"><i></i><div><h4>${inf.title}</h4><div class="tx-en">${esc(inf.en)}</div></div></div>`;
      h += `<p class="tx-desc">${inf.desc}</p>`;
      if (inf.ins.length) h += `<div class="tx-io"><div class="tx-io-label">输入</div>${inf.ins.map(tensorHtml).join("")}</div>`;
      if (inf.outs.length) h += `<div class="tx-io"><div class="tx-io-label">输出</div>${inf.outs.map(tensorHtml).join("")}</div>`;
      h += `<div class="tx-formula">\\[${inf.tex}\\]</div>`;
      h += `<dl class="tx-meta"><dt>代码</dt><dd><code>${esc(inf.code)}</code></dd>`;
      if (inf.params) h += `<dt>参数</dt><dd>${inf.params}</dd>`;
      h += `</dl><div class="tx-actions">`;
      if (inf.expand && view.id === "top") h += `<button type="button" class="viz-btn viz-btn--primary" data-expand="${inf.expand}">展开内部 →</button>`;
      if (sec) h += `<a class="tx-link" href="#${sec[0]}">读${esc(sec[1])} ↓</a>`;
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
        crumb.innerHTML = `<span class="tx-crumb-here">整体结构</span><span class="tx-crumb-hint">Encoder（左）· Decoder（右）</span>`;
      } else {
        crumb.innerHTML = `<button type="button" class="tx-back" data-view="top">← 整体结构</button><span class="tx-crumb-sep">›</span><span class="tx-crumb-here">${esc(view.title)}</span>`;
      }
      dimsEl.innerHTML = `B = ${D.B}，S = ${D.S}，T = ${D.T}，d = ${D.d}，h = ${D.h}，d<sub>h</sub> = ${D.d_h}，d<sub>ff</sub> = ${D.d_ff}，|𝒱| = ${D.V}`;
      playBtn.textContent = state.timer ? "暂停" : "自动播放";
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
  }

  window.NoteViz.define("transformer", init);
})();
