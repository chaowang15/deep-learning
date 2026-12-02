"""Compare an English translation with its Chinese source, structure only.

    python3 code/tools/check_translation.py <slug> [<slug> ...]

Reads <slug>/index.md (or index.html) and en/<slug>/index.md and checks that the translation keeps:
section numbers and heading levels, display and inline math, code blocks (and their non-comment
lines), figures, inline SVGs, <details> blocks, reference and equation anchors, images, and links.
Also reports Chinese characters left in the English file outside code. Prints one line per problem;
exit code 1 if any. It does not judge the translation itself.
"""
import os
import re
import sys

CJK = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")


def read(path):
    return open(path, encoding="utf-8").read() if os.path.exists(path) else None


def body(s):
    return s.split("---", 2)[2] if s.startswith("---") else s


def fences(s, with_lang=False):
    found = re.findall(r"^```([^\n]*)\n([\s\S]*?)^```", s, re.M)
    return found if with_lang else [body for _, body in found]


def code_skeleton(block):
    """Code lines without comments and string contents, so translated comments/messages do not count."""
    out = []
    block = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', '""', block)
    for line in block.split("\n"):
        line = re.sub(r"#.*$", "", line)
        line = re.sub(r"//.*$", "", line)
        line = re.sub(r'"[^"\n]*"|\'[^\'\n]*\'', '""', line)
        line = line.strip()
        if line:
            out.append(line)
    return out


def headings(s):
    no_code = re.sub(r"^```[\s\S]*?^```", "", s, flags=re.M)
    hs = re.findall(r"^(#{2,4}) +(.+)$", no_code, re.M)
    hs += [("#" * int(l), t) for l, t in re.findall(r"<h([234])[^>]*>(.*?)</h\1>", no_code, re.S)]
    return [(len(h), (re.match(r"(\d+(?:\.\d+)*)\.?\s", re.sub(r"<[^>]+>", "", t).strip()) or [None, None])[1]) for h, t in hs]


def counts(s):
    no_code = re.sub(r"^```[\s\S]*?^```", "", s, flags=re.M)
    return {
        "display/inline math ($$)": no_code.count("$$"),
        "code blocks": len(fences(s)),
        "<figure>": len(re.findall(r"<figure\b", s)),
        "<svg>": len(re.findall(r"<svg\b", s)),
        "<details>": len(re.findall(r"<details\b", s)),
        "ref anchors": len(re.findall(r'id="ref-\d+"', s)),
        "eq anchors": len(re.findall(r'id="eq-\d+"', s)),
        "images": len(re.findall(r"<img\b|!\[[^\]]*\]\(", s)),
        "data-viz": s.count("data-viz="),
        "links": len(re.findall(r"\]\(|href=\"", no_code)),
    }


def check(slug):
    src = read(os.path.join(slug, "index.md")) or read(os.path.join(slug, "index.html"))
    en = read(os.path.join("en", slug, "index.md")) or read(os.path.join("en", slug, "index.html"))
    if src is None:
        return [f"{slug}: no Chinese source"]
    if en is None:
        return [f"{slug}: no en/{slug}/index.md"]
    probs = []
    fm = en.split("---", 2)[1] if en.startswith("---") else ""
    for key in ("layout:", "lang: en", "title:", "date:", "tags:", "summary:"):
        if key not in fm:
            probs.append(f"{slug}: front matter missing `{key}`")
    a, b = body(src), body(en)
    ha, hb = headings(a), headings(b)
    if [h for h in ha] != [h for h in hb]:
        probs.append(f"{slug}: headings differ: zh {len(ha)} {[n for _, n in ha if n]} vs en {len(hb)} {[n for _, n in hb if n]}")
    ca, cb = counts(a), counts(b)
    for k in ca:
        if ca[k] != cb[k]:
            probs.append(f"{slug}: {k}: zh {ca[k]} vs en {cb[k]}")
    fa, fb = fences(a, True), fences(b)
    for i, ((lang, x), y) in enumerate(zip(fa, fb), 1):
        if lang.strip() != "text" and code_skeleton(x) != code_skeleton(y):
            probs.append(f"{slug}: code block {i} changed beyond comments/strings")
    no_code = re.sub(r"^```[\s\S]*?^```", "", b, flags=re.M)
    no_code = re.sub(r'lang="zh-CN"[^>]*>[^<]*', "", no_code)
    no_code = re.sub(r"\]\([^)\s]*\)|href=\"[^\"]*\"", "", no_code)  # link targets (fallback links to Chinese pages)
    left = [m.group(0) for m in re.finditer(r".{0,20}" + CJK.pattern + r"+.{0,20}", no_code)]
    if left:
        probs.append(f"{slug}: {len(left)} spots with Chinese left, e.g. {left[:3]}")
    for i, y in enumerate(fb, 1):
        if CJK.search(y):
            probs.append(f"{slug}: code block {i} still has Chinese")
            break
    wide = [l for y in fb for l in y.split("\n") if len(l) > 95]
    if wide:
        probs.append(f"{slug}: {len(wide)} code lines over 95 characters")
    return probs


if __name__ == "__main__":
    all_probs = [p for slug in sys.argv[1:] for p in check(slug.strip("/"))]
    print("\n".join(all_probs) if all_probs else "ok")
    sys.exit(1 if all_probs else 0)
