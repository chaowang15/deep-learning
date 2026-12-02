"""After a post is renumbered, point links from other posts (and the glossary) at the new sections.

    python3 code/tools/remap_section_links.py <old_site> <slug> <map.json>

<old_site> is a `jekyll build` of the repo *before* the renumbering (to read old heading ids).
<map.json> maps old section numbers to new ones, e.g. {"4.3": "5.3"}; unnumbered headings of the
old page are keyed by their path, e.g. {"背景": "1", "背景/数值示例：…": "8.5"}.

Every link to /deep-learning/<slug>/#<anchor> or /deep-learning/en/<slug>/#<anchor> in other posts
becomes #sec-<new>, and "第 N 节" / "Section N" in the link text is updated. `#sec-N` entries in
_data/glossary.yml are renumbered the same way. Then build again and run
resolve_section_links.py on the changed files to turn #sec-N into real anchors.
Run it exactly once per renumbering: a second run would map the new #sec-N numbers again.
"""
import glob
import html
import json
import re
import sys
import urllib.parse

old_site, slug, map_path = sys.argv[1:4]
mapping = json.load(open(map_path, encoding="utf-8"))
NUM = re.compile(r"^(\d+(?:\.\d+)*)\.?\s")


def old_table(page):
    """Old page: heading id -> new section number."""
    try:
        src = open(f"{old_site}/{page}/index.html", encoding="utf-8").read()
    except FileNotFoundError:
        return {}
    table, h2 = {}, None
    for level, hid, inner in re.findall(r'<h([234])[^>]*\bid="([^"]+)"[^>]*>(.*?)</h\1>', src, re.S):
        text = html.unescape(re.sub(r"<[^>]+>", "", inner)).strip()
        m = NUM.match(text)
        if level == "2":
            h2 = None if m else text
        if m:
            key = m.group(1)
        elif level == "2":
            key = text
        elif h2:
            key = f"{h2}/{text}"
        else:
            continue
        new = mapping.get(key) or mapping.get(re.sub(r"^(Background|背景)", "背景", key))
        if new is not None:
            table[hid] = (m.group(1) if m else None, new)
    return table


tables = {"": old_table(slug), "en/": old_table(f"en/{slug}")}
link = re.compile(r"\[([^\]]*)\]\(/deep-learning/(en/)?" + re.escape(slug) + r"/#([^)\s]+)\)")
href = re.compile(r'href="/deep-learning/(en/)?' + re.escape(slug) + r'/#([^"]+)"')


def lookup(lang, anchor):
    anchor = urllib.parse.unquote(anchor)
    if anchor.startswith("sec-"):
        old = anchor[4:]
        return old, mapping.get(old, old)
    return tables[lang or ""].get(anchor, (None, None))


def fix_text(text, old, new):
    if not old or old == new:
        return text
    return re.sub(r"(第\s*|Section\s+)" + re.escape(old) + r"(?![\d.]*\d)", lambda m: m.group(1) + new, text)


unknown = []
changed = []
for path in sorted(glob.glob("*/index.md") + glob.glob("en/*/index.md")):
    if path in (f"{slug}/index.md", f"en/{slug}/index.md"):
        continue
    s = open(path, encoding="utf-8").read()

    def repl(m):
        text, lang, anchor = m.groups()
        old, new = lookup(lang, anchor)
        if new is None:
            unknown.append((path, anchor))
            return m.group(0)
        return f"[{fix_text(text, old, new)}](/deep-learning/{lang or ''}{slug}/#sec-{new})"

    def repl_href(m):
        lang, anchor = m.groups()
        old, new = lookup(lang, anchor)
        if new is None:
            unknown.append((path, anchor))
            return m.group(0)
        return f'href="/deep-learning/{lang or ""}{slug}/#sec-{new}"'

    s2 = href.sub(repl_href, link.sub(repl, s))
    if s2 != s:
        open(path, "w", encoding="utf-8").write(s2)
        changed.append(path)

g = "_data/glossary.yml"
s = open(g, encoding="utf-8").read()


def repl_gloss(m):
    anchor = m.group(2)
    old, new = lookup("", anchor)
    if new is None:
        unknown.append((g, anchor))
        return m.group(0)
    return f"{m.group(1)}#sec-{new}"


s2 = re.sub(r'(/' + re.escape(slug) + r'/)#([^"\s,\]]+)', repl_gloss, s)
if s2 != s:
    open(g, "w", encoding="utf-8").write(s2)
    changed.append(g)
print("\n".join(changed))
for p, a in unknown:
    print(f"unknown anchor: {p}: #{a}")
