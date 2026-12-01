"""Turn section placeholders in post Markdown into real heading anchors.

Write a section link as
    [DDPM 第 4.3 节](/deep-learning/ddpm-from-scratch/#sec-4.3)   (another post)
    [第 7.1 节](#sec-7.1)                                          (same post)
and run, from the repo root, after `jekyll build -d <site>`:
    python code/tools/resolve_section_links.py <site> <post.md> [<post.md> ...]

The script reads the built HTML of the target page, finds the h2/h3 whose text
starts with that section number ("4.3 ..." or "4. ..."), and replaces
`#sec-4.3` with the id Jekyll generated for it. Unknown sections are reported
and left unchanged. Run jekyll build again afterwards.
"""
import html
import os
import re
import sys

site, posts = sys.argv[1], sys.argv[2:]
cache = {}


def anchors(slug):
    if slug not in cache:
        path = os.path.join(site, slug, "index.html")
        table = {}
        if os.path.exists(path):
            src = open(path, encoding="utf-8").read()
            for hid, inner in re.findall(r'<h[234][^>]*\bid="([^"]+)"[^>]*>(.*?)</h[234]>', src, re.S):
                text = html.unescape(re.sub(r"<[^>]+>", "", inner)).strip()
                m = re.match(r"^(\d+(?:\.\d+)*)\.?\s", text)
                if m and m.group(1) not in table:
                    table[m.group(1)] = hid
        cache[slug] = table
    return cache[slug]


bad = 0
for post in posts:
    own = os.path.relpath(os.path.dirname(os.path.abspath(post)))
    s = open(post, encoding="utf-8").read()

    def repl(m):
        global bad
        prefix, slug, num = m.group(1), m.group(2) or own, m.group(3)
        hid = anchors(slug).get(num)
        if hid is None:
            print(f"{post}: no section {num} in {slug}")
            bad += 1
            return m.group(0)
        return f"{prefix}#{hid})"

    s2 = re.sub(r"(\]\((?:/deep-learning/((?:en/)?[a-z0-9-]+)/)?)#sec-(\d+(?:\.\d+)*)\)", repl, s)

    def repl_href(m):
        global bad
        prefix, slug, num = m.group(1), m.group(2) or own, m.group(3)
        hid = anchors(slug).get(num)
        if hid is None:
            print(f"{post}: no section {num} in {slug}")
            bad += 1
            return m.group(0)
        return f'{prefix}#{hid}"'

    s2 = re.sub(r'(href="(?:/deep-learning/((?:en/)?[a-z0-9-]+)/)?)#sec-(\d+(?:\.\d+)*)"', repl_href, s2)
    if s2 != s:
        open(post, "w", encoding="utf-8").write(s2)
        print(f"{post}: updated")
sys.exit(1 if bad else 0)
