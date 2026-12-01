"""Point cross-post links in English pages at the right language.

Run from the repo root after `jekyll build -d <site>`:

    python3 code/tools/en_links.py <site>

For every en/<slug>/index.md:
  1. A link to /deep-learning/en/<other>/... whose English page does not exist yet is pointed at the
     Chinese page instead (/deep-learning/<other>/...), keeping the #sec-N placeholder.
  2. A link to a Chinese page /deep-learning/<other>/#<anchor> whose English page now exists is pointed
     back at /deep-learning/en/<other>/#sec-N (N is read from the Chinese heading the anchor belongs to).
Then run code/tools/resolve_section_links.py on the English files (and build again) to turn the
#sec-N placeholders into real anchors.
"""
import glob
import html
import os
import re
import sys
import urllib.parse

site = sys.argv[1]
NUM = re.compile(r"^(\d+(?:\.\d+)*)\.?\s")
heads = {}


def zh_sections(slug):
    """Chinese page: heading id -> section number."""
    if slug not in heads:
        table = {}
        path = os.path.join(site, slug, "index.html")
        if os.path.exists(path):
            src = open(path, encoding="utf-8").read()
            for hid, inner in re.findall(r'<h[234][^>]*\bid="([^"]+)"[^>]*>(.*?)</h[234]>', src, re.S):
                m = NUM.match(html.unescape(re.sub(r"<[^>]+>", "", inner)).strip())
                if m:
                    table[html.unescape(hid)] = m.group(1)
        heads[slug] = table
    return heads[slug]


def has_en(slug):
    return os.path.exists(os.path.join("en", slug, "index.md")) or os.path.exists(os.path.join("en", slug, "index.html"))


LINK = re.compile(r"(\]\(|href=\")/deep-learning/(en/)?([a-z0-9-]+)/(#[^)\s\"]*)?(\)|\")")
changed = 0
for f in sorted(glob.glob("en/*/index.md") + glob.glob("en/*/index.html")):
    s = open(f, encoding="utf-8").read()

    def repl(m):
        global changed
        open_, en, slug, frag, close = m.group(1), m.group(2), m.group(3), m.group(4) or "", m.group(5)
        if slug == "glossary" and not has_en("glossary"):
            return m.group(0) if not en else f"{open_}/deep-learning/{slug}/{frag}{close}"
        if en and not has_en(slug):
            changed += 1
            return f"{open_}/deep-learning/{slug}/{frag}{close}"
        if not en and has_en(slug):
            anchor = urllib.parse.unquote(frag[1:]) if frag else ""
            if anchor.startswith("sec-") or not anchor:
                new = frag
            else:
                num = zh_sections(slug).get(anchor)
                if num is None:
                    print(f"{f}: cannot map /{slug}/#{anchor} to a section number; left as is")
                    return m.group(0)
                new = f"#sec-{num}"
            changed += 1
            return f"{open_}/deep-learning/en/{slug}/{new}{close}"
        return m.group(0)

    t = LINK.sub(repl, s)
    if t != s:
        open(f, "w", encoding="utf-8").write(t)
        print(f"{f}: updated")
print(f"{changed} links changed")
