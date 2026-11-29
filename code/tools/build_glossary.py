"""Generate glossary/index.md from _data/glossary.yml.

Each term's `home` ("/post/#sec-N" or "/post/") is resolved to the real heading
anchor of the built site, and the heading text is printed so the mapping can be
checked by eye. Run from the repo root after `jekyll build -d <site>`:
    python code/tools/build_glossary.py <site> [--check]
--check only prints term -> heading; without it the page body is (re)written.
"""
import html
import os
import re
import sys

import yaml

site = sys.argv[1]
check = "--check" in sys.argv
groups = yaml.safe_load(open("_data/glossary.yml", encoding="utf-8"))
cache = {}


def page(slug):
    if slug not in cache:
        src = open(os.path.join(site, slug, "index.html"), encoding="utf-8").read()
        title = html.unescape(re.search(r"<title>(.*?)</title>", src, re.S).group(1)).split(" | ")[0].strip()
        table = {}
        for hid, inner in re.findall(r'<h[234][^>]*\bid="([^"]+)"[^>]*>(.*?)</h[234]>', src, re.S):
            table["#" + hid] = (hid, html.unescape(re.sub(r"<[^>]+>", "", inner)).strip())
        for hid, inner in re.findall(r'<h[234][^>]*\bid="([^"]+)"[^>]*>(.*?)</h[234]>', src, re.S):
            text = html.unescape(re.sub(r"<[^>]+>", "", inner)).strip()
            m = re.match(r"^(\d+(?:\.\d+)*)\.?\s", text)
            if m and m.group(1) not in table:
                table[m.group(1)] = (hid, text)
        cache[slug] = (title, table)
    return cache[slug]


def short(title):
    # "神经网络基础：从 MLP 到 U-Net" -> "神经网络基础"
    return re.split(r"[：:]", title)[0].strip()


bad = 0
out = []
n = 0
for g in groups:
    out.append(f"## {g['group']}\n\n| 术语 | 是什么 | 详细讲解 |\n|---|---|---|")
    for t in g["terms"]:
        links = []
        for i, ref in enumerate([t["home"]] + t.get("also", [])):
            m = re.match(r"^/([a-z0-9-]+)/(?:#sec-([\d.]+)|(#.+))?$", ref)
            slug, sec = m.group(1), m.group(2) or m.group(3)
            title, table = page(slug)
            if sec:
                if sec not in table:
                    print(f"!! {t['term']}: no section {sec} in {slug}")
                    bad += 1
                    continue
                hid, text = table[sec]
                links.append(f"[{short(title)} · {text}](/deep-learning/{slug}/#{hid})")
            else:
                text = "(whole post)"
                links.append(f"[{short(title)}](/deep-learning/{slug}/)")
            if check:
                print(f"{'  also' if i else t['term']:<24} {slug:<26} {text}")
        link = links[0] + (("<br>另见 " + "；".join(links[1:])) if len(links) > 1 else "")
        shown = []
        for a in t.get("aka", []):  # aka also holds search variants; show each spelling once
            if a.lower() not in t["term"].lower() and a.lower() not in [x.lower() for x in shown]:
                shown.append(a)
        name = t["term"] + (f"（{'、'.join(shown)}）" if shown else "")
        out.append(f"| **{name}** | {t['gloss']} | {link} |")
        n += 1
    out.append("")

if not check:
    path = "glossary/index.md"
    src = open(path, encoding="utf-8").read()
    head, _, _ = src.partition("<!-- glossary:start -->")
    _, _, tail = src.partition("<!-- glossary:end -->")
    open(path, "w", encoding="utf-8").write(
        head + "<!-- glossary:start -->\n\n" + "\n".join(out) + "\n<!-- glossary:end -->" + tail)
    print(f"wrote {n} terms")
sys.exit(1 if bad else 0)
