"""Check (and optionally fix) the first mention of every glossary term in every post.

Rule (blog convention): the first time a post mentions a term, it either explains it
(the post is the term's `home` or one of its `also` sections in _data/glossary.yml) or
links to where it is explained. A paragraph that links to the home/also post (any
section) or to /glossary/ counts as linked.

Only prose counts: front matter, code, math, HTML/SVG, headings, link texts and the
参考资料 section are skipped.

    python code/tools/check_first_mentions.py [post ...]          # report
    python code/tools/check_first_mentions.py --fix [post ...]    # insert links

--fix inserts `（见[<post> 第 N 节](/deep-learning/<post>/#sec-N)）` right after the
first mention (or merges `，见[...]` into a parenthesis that already follows the term).
Afterwards build the site and run resolve_section_links.py to turn #sec-N into anchors.
"""
import os
import re
import sys

import yaml

SHORT = {
    "math-foundation": "数学基础", "nn-basics": "神经网络基础", "generative-models-1-vae": "VAE 篇",
    "generative-models-2-gan": "GAN 篇", "diffusion-study": "扩散模型原理", "ddpm-from-scratch": "DDPM 篇",
    "ddim": "DDIM 篇", "flow-matching": "Flow Matching 篇", "score-sde": "Score SDE 篇",
    "transformer-study": "Transformer 篇", "vit-clip": "ViT 和 CLIP 篇", "latent-diffusion": "LDM 篇",
    "stable-diffusion": "SD 篇", "dit": "DiT 篇", "lora": "LoRA 篇", "controlnet": "ControlNet 篇",
    "t2i-adapter": "T2I-Adapter 篇", "ip-adapter": "IP-Adapter 篇", "consistency-models": "一致性模型篇",
    "fast-video-diffusion": "快速视频扩散篇", "llm-basics": "LLM 基础", "gpt2-from-scratch": "GPT-2 篇", "gpt2-backprop": "GPT-2 手写反向传播篇",
    "gpt2-to-llama": "Llama 篇", "large-scale-training": "大规模训练", "efficient-inference": "高效推理", "sft-dpo": "SFT 和 DPO 篇", "grpo": "GRPO 篇", "metrics": "评测指标篇", "moe": "MoE 篇", "llava": "LLaVA 篇", "3d-basics": "三维基础篇", "3d-animation": "三维动画篇", "nerf": "NeRF 篇", "triplane": "Triplane 篇", "3dgs": "3DGS 篇",
    "3dgen-overview": "三维生成全景篇",
    "3dgen-mesh": "从场到 mesh 篇",
    "3dgen-vecset": "Vecset 篇",
    "3dgen-sparse": "稀疏体素篇",
    "3dgen-texture-mv": "多视角贴图篇",
    "3dgen-pbr": "PBR 篇",
    "3dgen-assets": "可用资产篇",
    "uv-texture": "UV 和贴图篇",
    "audio-driven-lipsync": "音频驱动篇",
    "video-diffusion-basics": "视频生成基础篇",
    "talking-head-basics": "数字人基础篇",
}
SKIP_POSTS = {"glossary", "generative-models", "ddpm-code-01"}

groups = yaml.safe_load(open("_data/glossary.yml", encoding="utf-8"))
terms = [t for g in groups for t in g["terms"]]


def slug_of(ref):
    return ref.split("/")[1]


def mask(src, link_text=False):
    """Same-length copy of src with everything that is not prose replaced by \\0.
    link_text=True keeps the text of Markdown links (only their targets are blanked)."""
    m = list(src)

    def blank(a, b):
        m[a:b] = "\0" * (b - a)

    pats = [
        r"\A---\n.*?\n---\n", r"```.*?```", r"<(svg|style|script|figure|details-skip)\b.*?</\1>",
        r"\$\$.*?\$\$", r"`[^`\n]*`", r"\]\([^)\n]*\)" if link_text else r"\[[^\]\n]*\]\([^)\n]*\)", r"<[^>\n]+>", r"(?m)^#[^\n]*$",
    ]
    for p in pats:
        for x in re.finditer(p, src, re.S):
            blank(x.start(), x.end())
    # 参考资料 section: from its heading to the next "## "
    r = re.search(r"(?m)^## 参考资料.*?(?=^## )", src, re.S)
    if r:
        blank(r.start(), r.end())
    return "".join(m)


def find(name, text, start=0, not_after=()):
    """First match of name in text that is prose: not in a table row, not inside an open
    parenthesis on its line, and not preceded by one of not_after."""
    if re.match(r"^[\x00-\x7f]+$", name):
        pat = r"(?<![A-Za-z0-9-])" + re.escape(name) + r"(?![A-Za-z0-9])"
    else:
        pat = re.escape(name)
    for x in re.compile(pat).finditer(text, start):
        line_start = text.rfind("\n", 0, x.start()) + 1
        before = text[line_start:x.start()]
        if before.lstrip(" >").startswith("|"):
            continue
        if before.count("（") > before.count("）") or before.count("(") > before.count(")"):
            continue
        if any(text[max(0, x.start() - len(p)):x.start()] == p for p in not_after):
            continue
        if re.match(r" ?篇", text[x.end():x.end() + 2]):  # "DDPM 篇" names a post, not the term
            continue
        return x
    return None


def para_span(src, pos):
    a = src.rfind("\n\n", 0, pos)
    b = src.find("\n\n", pos)
    return (a + 2 if a >= 0 else 0), (b if b >= 0 else len(src))


def insertion(src, pos_end, home):
    m = re.match(r"^/([a-z0-9-]+)/#sec-([\d.]+)$", home)
    if m:
        slug, sec = m.groups()
        link = f"[{SHORT[slug]}第 {sec} 节](/deep-learning/{slug}/#sec-{sec})"
    else:
        slug = slug_of(home)
        link = f"[{SHORT[slug]}](/deep-learning{home})"
    i = pos_end
    while src.startswith("**", i) or src.startswith("*", i):
        i += 1 if not src.startswith("**", i) else 2
    if src.startswith("（", i):  # merge into the parenthesis that already follows
        depth, j = 0, i
        while j < len(src):
            if src[j] == "（":
                depth += 1
            elif src[j] == "）":
                depth -= 1
                if depth == 0:
                    break
            elif src[j] == "\n":
                j = -1
                break
            j += 1
        if j > 0:
            return j, f"，见{link}"
    return i, f"（见{link}）"


def check(post, fix):
    path = os.path.join(post, "index.md")
    src = open(path, encoding="utf-8").read()
    edits, report = [], []
    for t in terms:
        homes = [slug_of(t["home"])] + [slug_of(a) for a in t.get("also", [])]
        if post in homes or post in t.get("skip", []):
            continue
        masked, masked_l = mask(src), mask(src, link_text=True)
        hits = [x for n in [t["term"]] + t.get("aka", []) if (x := find(n, masked, 0, t.get("not_after", ())))]
        if not hits:
            continue
        first = min(hits, key=lambda x: x.start())
        names = [t["term"]] + t.get("aka", [])
        anyhit = [x for n in names if (x := find(n, masked_l, 0, t.get("not_after", ())))]
        if min(x.start() for x in anyhit) < first.start():
            continue  # first mention is the text of a link: already linked somewhere
        a, b = para_span(src, first.start())
        para = src[a:b]
        if any(f"/deep-learning/{h}/" in para for h in homes) or "/deep-learning/glossary/" in para:
            continue
        line = re.sub(r"\s+", " ", src[max(a, first.start() - 40):first.end() + 40])
        report.append(f"{post}\t{t['term']}\t{line}")
        edits.append(insertion(src, first.end(), t["home"]))
    if fix and edits:
        for pos, text in sorted(set(edits), reverse=True):
            src = src[:pos] + text + src[pos:]
        open(path, "w", encoding="utf-8").write(src)
    return report


args = [a for a in sys.argv[1:] if a != "--fix"]
posts = [p.strip("/") for p in args] or sorted(
    d for d in os.listdir(".") if os.path.isfile(os.path.join(d, "index.md")) and d not in SKIP_POSTS)
total = 0
for post in posts:
    for r in check(post, "--fix" in sys.argv):
        print(r)
        total += 1
print(f"# {total} first mentions without a link{' (fixed)' if '--fix' in sys.argv else ''}", file=sys.stderr)
